# Databricks notebook source
# MAGIC %md
# MAGIC # Module 2: Transformations with PySpark & Delta Lake
# MAGIC
# MAGIC Now that we have earthquake and air quality data, let's transform it.
# MAGIC
# MAGIC **What You'll Learn:**
# MAGIC - PySpark DataFrame operations (filter, group, join, window functions)
# MAGIC - Geospatial calculations (distance between points)
# MAGIC - Delta Lake features (schema evolution, time travel)
# MAGIC - Writing clean transformation pipelines

# COMMAND ----------

# DBTITLE 1,Configuration
# Configuration — fill in your catalog and schema
dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

assert CATALOG, "Please set the 'catalog' widget at the top of the notebook."
assert SCHEMA, "Please set the 'schema' widget at the top of the notebook."

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Using: {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC > **Don't worry about memorizing these imports.** PySpark has many built-in functions -- we're importing only the ones we need. They work like SQL functions but written in Python syntax. If you prefer SQL, we show SQL alternatives throughout.

# COMMAND ----------

from pyspark.sql.functions import (
    col, avg, count, max as spark_max, min as spark_min,
    year, month, dayofweek, when, lit, radians, sin, cos, asin, sqrt, pow,
    dense_rank, lag
)
from pyspark.sql.window import Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load our Delta tables from Module 1

# COMMAND ----------

earthquakes = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")
air_quality = spark.table(f"{CATALOG}.{SCHEMA}.epa_air_quality")

print(f"Earthquakes: {earthquakes.count()} rows")
print(f"Air Quality: {air_quality.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Earthquake Analysis

# COMMAND ----------

# MAGIC %md
# MAGIC ### Categorize earthquakes by severity

# COMMAND ----------

# MAGIC %md
# MAGIC Let's categorize earthquakes by severity so we can understand the distribution of dangerous vs. minor events.

# COMMAND ----------

earthquakes_categorized = earthquakes.withColumn(
    "severity",
    when(col("magnitude") >= 7.0, "Major")
    .when(col("magnitude") >= 6.0, "Strong")
    .when(col("magnitude") >= 5.0, "Moderate")
    .otherwise("Light")
)

# Summary by severity
display(
    earthquakes_categorized
    .groupBy("severity")
    .agg(
        count("*").alias("count"),
        avg("magnitude").alias("avg_magnitude"),
        avg("depth_km").alias("avg_depth_km"),
    )
    .orderBy(col("count").desc())
)

# COMMAND ----------

# MAGIC %md
# MAGIC **SQL alternative** -- same result:

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   CASE WHEN magnitude >= 7 THEN 'Major'
# MAGIC        WHEN magnitude >= 6 THEN 'Strong'
# MAGIC        WHEN magnitude >= 5 THEN 'Moderate'
# MAGIC        ELSE 'Light' END as severity,
# MAGIC   COUNT(*) as count, ROUND(AVG(magnitude), 2) as avg_magnitude, ROUND(AVG(depth_km), 1) as avg_depth_km
# MAGIC FROM earthquakes
# MAGIC GROUP BY severity
# MAGIC ORDER BY count DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Geospatial: Haversine distance calculation
# MAGIC
# MAGIC The **Haversine formula** calculates the straight-line distance between two points on Earth's
# MAGIC surface, accounting for the Earth's curvature. Think of it as measuring "as the crow flies"
# MAGIC distance using latitude and longitude coordinates.
# MAGIC
# MAGIC We'll use it to find how far each earthquake was from San Francisco.
# MAGIC
# MAGIC > **Deep Dive (optional):** The math below is interesting but not required to understand
# MAGIC > the rest of the workshop. The key takeaway is: given two lat/lng pairs, this function
# MAGIC > returns the distance in kilometers.

# COMMAND ----------

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate distance between two points on Earth in km using Haversine formula."""
    R = 6371.0  # Earth's radius in km

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    return R * c

# Distance from San Francisco
SF_LAT, SF_LON = 37.7749, -122.4194
# lit() wraps a plain Python value so PySpark can use it in column expressions (like a constant for every row)

earthquakes_with_dist = earthquakes_categorized.withColumn(
    "distance_from_sf_km",
    haversine_distance(lit(SF_LAT), lit(SF_LON), col("latitude"), col("longitude"))
)

# Closest earthquakes to SF
display(
    earthquakes_with_dist
    .orderBy("distance_from_sf_km")
    .select("place", "magnitude", "severity", "distance_from_sf_km", "latitude", "longitude")
    .limit(10)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Window functions: Rank earthquakes by magnitude per region
# MAGIC
# MAGIC **Window functions** let you perform calculations across related rows -- for example,
# MAGIC ranking earthquakes within each region without collapsing the data into groups.
# MAGIC If you know SQL, this is the `OVER(PARTITION BY ... ORDER BY ...)` pattern.

# COMMAND ----------

# Extract rough region from place name
from pyspark.sql.functions import split, element_at

earthquakes_region = earthquakes_with_dist.withColumn(
    "region", element_at(split(col("place"), ", "), -1)
)

# Rank within each region
window_spec = Window.partitionBy("region").orderBy(col("magnitude").desc())

ranked = earthquakes_region.withColumn(
    "rank_in_region", dense_rank().over(window_spec)
)

# Top earthquake per region
display(
    ranked
    .filter(col("rank_in_region") == 1)
    .select("region", "place", "magnitude", "severity", "depth_km")
    .orderBy(col("magnitude").desc())
    .limit(15)
)

# COMMAND ----------

# MAGIC %md
# MAGIC **SQL alternative** -- same result:

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH ranked AS (
# MAGIC   SELECT *,
# MAGIC     ELEMENT_AT(SPLIT(place, ', '), -1) as region,
# MAGIC     DENSE_RANK() OVER (PARTITION BY ELEMENT_AT(SPLIT(place, ', '), -1) ORDER BY magnitude DESC) as rank_in_region
# MAGIC   FROM earthquakes
# MAGIC )
# MAGIC SELECT region, place, magnitude, depth_km
# MAGIC FROM ranked
# MAGIC WHERE rank_in_region = 1
# MAGIC ORDER BY magnitude DESC
# MAGIC LIMIT 15

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Air Quality Transformations

# COMMAND ----------

# Average AQI by state
state_aqi = (
    air_quality
    .groupBy("state")
    .agg(
        avg("aqi").alias("avg_aqi"),
        spark_max("aqi").alias("max_aqi"),
        count("*").alias("num_readings"),
    )
    .orderBy(col("avg_aqi").desc())
)

display(state_aqi)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Find cities with unhealthy air quality days
# MAGIC
# MAGIC The **Air Quality Index (AQI)** measures pollution levels:
# MAGIC - **0-50:** Good
# MAGIC - **51-100:** Moderate
# MAGIC - **101-150:** Unhealthy for sensitive groups
# MAGIC - **151-200:** Unhealthy
# MAGIC - **201+:** Very unhealthy / Hazardous
# MAGIC
# MAGIC Let's find cities that exceeded the "unhealthy" threshold (AQI > 100).

# COMMAND ----------

unhealthy_days = (
    air_quality
    .filter(col("aqi") > 100)
    .groupBy("state", "city")
    .agg(
        count("*").alias("unhealthy_days"),
        avg("aqi").alias("avg_unhealthy_aqi"),
        avg("pm25_mean").alias("avg_pm25"),
    )
    .orderBy(col("unhealthy_days").desc())
)

display(unhealthy_days.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Delta Lake Features

# COMMAND ----------

# MAGIC %md
# MAGIC **Schema evolution** means you can add new columns to an existing table without breaking anything.
# MAGIC **Time travel** means Delta Lake keeps previous versions of your data, so you can "go back in time"
# MAGIC and see what the data looked like before a change -- like version history in Google Docs.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Schema evolution — add new columns seamlessly

# COMMAND ----------

# Add a risk_score column to our earthquake data
enriched_earthquakes = earthquakes_with_dist.withColumn(
    "risk_score",
    (col("magnitude") * 10 + col("significance") * 0.1 - col("depth_km") * 0.05)
)

# Overwrite with schema merge enabled
(
    enriched_earthquakes.write
    .mode("overwrite")
    .option("overwriteSchema", "true")  # overwriteSchema allows us to change the table's column structure (we're adding the new risk_score column)
    .saveAsTable(f"{CATALOG}.{SCHEMA}.earthquakes")
)

print("Updated Delta table with risk_score column")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Time travel — query previous versions

# COMMAND ----------

# Read version 0 (before we added risk_score)
v0 = spark.read.option("versionAsOf", 0).table(f"{CATALOG}.{SCHEMA}.earthquakes")
print(f"Version 0 columns: {v0.columns}")

# Read latest version
v1 = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")
print(f"Latest columns: {v1.columns}")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- View the Delta table history
# MAGIC DESCRIBE HISTORY earthquakes

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Takeaways
# MAGIC
# MAGIC - **PySpark** gives you SQL-like operations on massive datasets
# MAGIC - **Haversine formula** is essential for geospatial distance calculations
# MAGIC - **Window functions** let you rank/compare within groups
# MAGIC - **ACID transactions** -- your data won't be corrupted even if something fails mid-write (like how a bank transfer either fully completes or fully rolls back)
# MAGIC - **Delta Lake** provides schema evolution and time travel out of the box
# MAGIC
# MAGIC ➡️ Next up: [03_ml_mlflow]($./03_ml_mlflow) — let's train ML models on this data!

# COMMAND ----------


