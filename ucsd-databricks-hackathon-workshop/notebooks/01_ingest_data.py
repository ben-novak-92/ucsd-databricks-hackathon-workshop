# Databricks notebook source
# MAGIC %md
# MAGIC # Module 1: Ingesting Atmospheric & Geospatial Data
# MAGIC
# MAGIC In this notebook, we'll pull real-world data from public APIs directly into Databricks.
# MAGIC No cloud storage setup needed — just API calls from the notebook.
# MAGIC
# MAGIC **What's an API?** An **API** (Application Programming Interface) is a way for programs to request data from a website. Instead of downloading a file manually, your code sends a request to a URL and gets structured data back.
# MAGIC
# MAGIC **Data Sources:**
# MAGIC - USGS Earthquake API (real-time seismic data)
# MAGIC - EPA Air Quality System (pollution monitoring)
# MAGIC
# MAGIC **What You'll Learn:**
# MAGIC - How to ingest data from APIs (the most common type of web API)
# MAGIC - Loading data into Spark DataFrames
# MAGIC - Saving data as Unity Catalog managed tables (Delta)
# MAGIC - Understanding ingestion patterns (batch vs. API)
# MAGIC
# MAGIC > **Free Edition Note:** Outbound internet is restricted to trusted domains. If API calls
# MAGIC > fail, we have a CSV fallback approach using the USGS Earthquake Catalog direct download.
# MAGIC
# MAGIC > **A note on production ingestion:** In a production environment, you'd typically ingest data from cloud storage (S3, GCS) using tools like Auto Loader. On Free Edition, we pull directly from APIs, which works great for learning and hackathons.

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
# MAGIC ## 1. USGS Earthquake Data
# MAGIC
# MAGIC The USGS provides a free, no-auth-required API for real-time earthquake data worldwide.
# MAGIC This is great geospatial data — every record has lat/lng, magnitude, depth, and timestamps.

# COMMAND ----------

import requests
import json
from pyspark.sql.functions import col, from_unixtime, round as spark_round

# Pull last 30 days of significant earthquakes (M4.5+)
USGS_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_month.geojson"

response = requests.get(USGS_URL)
earthquake_data = response.json()

print(f"Fetched {len(earthquake_data['features'])} earthquakes")
print(f"Time range: {earthquake_data['metadata']['title']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Parse GeoJSON into a Spark DataFrame
# MAGIC
# MAGIC **GeoJSON** is a standard format for geographic data. It's just structured text (JSON) where each item is a 'feature' with 'properties' (like magnitude and place name) and 'geometry' (coordinates). The loop below flattens this nested structure into simple rows -- like converting a complex file into a spreadsheet.

# COMMAND ----------

# Flatten the nested API response into simple rows (one row per earthquake)
records = []
for feature in earthquake_data["features"]:
    props = feature["properties"]
    coords = feature["geometry"]["coordinates"]
    records.append({
        "id": feature["id"],
        "magnitude": float(props["mag"]) if props["mag"] is not None else None,
        "place": props["place"],
        "time_ms": props["time"],
        "tsunami": props["tsunami"],
        "longitude": float(coords[0]),
        "latitude": float(coords[1]),
        "depth_km": float(coords[2]),
        "felt": float(props.get("felt")) if props.get("felt") is not None else None,
        "significance": float(props.get("sig")) if props.get("sig") is not None else None,
    })

# Create Spark DataFrame
earthquakes_df = spark.createDataFrame(records)

# Computers often store time as milliseconds since January 1, 1970 ('epoch time'). Convert to a human-readable timestamp.
earthquakes_df = earthquakes_df.withColumn(
    "timestamp", from_unixtime(col("time_ms") / 1000)
).drop("time_ms")

display(earthquakes_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick stats

# COMMAND ----------

print(f"Total earthquakes: {earthquakes_df.count()}")
earthquakes_df.describe("magnitude", "depth_km").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. EPA Air Quality Data
# MAGIC
# MAGIC The EPA's AQS (Air Quality System) provides air pollution monitoring data across the US.
# MAGIC We'll use a curated sample of PM2.5 data — fine particulate matter that affects air quality
# MAGIC and health — covering 12 major cities across the US throughout 2024.
# MAGIC
# MAGIC > **Why a sample?** The full EPA annual file is ~200MB and can time out on Free Edition.
# MAGIC > This sample (hosted in the workshop repo) loads instantly and has enough data for all
# MAGIC > the transformations, ML, and visualizations in later notebooks.

# COMMAND ----------

import requests
import os
import io
import pandas as pd

# All three options return the CSV content as a string.
# We then parse it in-memory with pandas and convert to a Spark DataFrame —
# no temp files, no file: URIs, works reliably on Databricks serverless.

_INLINE_CSV = """State Code,County Code,Site Num,Parameter Code,POC,Latitude,Longitude,Datum,Parameter Name,Sample Duration,Pollutant Standard,Date Local,Units of Measure,Event Type,Observation Count,Observation Percent,Arithmetic Mean,1st Max Value,1st Max Hour,AQI,Local Site Name,Address,State Name,County Name,City Name,CBSA Name,Date of Last Change
6,37,1103,88101,3,34.0664,-118.2275,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,18.4,22.1,14,62,Los Angeles-North Main Street,1630 N Main St,California,Los Angeles,Los Angeles,Los Angeles-Long Beach-Anaheim CA,2024-02-01
6,37,1103,88101,3,34.0664,-118.2275,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-03-20,Micrograms/cubic meter (LC),None,1,100,11.2,14.8,10,47,Los Angeles-North Main Street,1630 N Main St,California,Los Angeles,Los Angeles,Los Angeles-Long Beach-Anaheim CA,2024-04-05
6,37,1103,88101,3,34.0664,-118.2275,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,32.6,45.2,13,93,Los Angeles-North Main Street,1630 N Main St,California,Los Angeles,Los Angeles,Los Angeles-Long Beach-Anaheim CA,2024-09-01
6,73,1002,88101,3,32.7353,-117.1548,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,8.9,11.2,10,37,San Diego-12th & Imperial,1260 Imperial Ave,California,San Diego,San Diego,San Diego-Chula Vista-Carlsbad CA,2024-02-01
6,73,1002,88101,3,32.7353,-117.1548,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,21.4,28.9,12,72,San Diego-12th & Imperial,1260 Imperial Ave,California,San Diego,San Diego,San Diego-Chula Vista-Carlsbad CA,2024-09-01
6,67,4001,88101,3,38.5666,-121.4942,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,38.9,55.3,14,109,Sacramento-Del Paso Manor,2701 Del Paso Rd,California,Sacramento,Sacramento,Sacramento-Roseville-Folsom CA,2024-09-01
6,67,4001,88101,3,38.5666,-121.4942,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-12-01,Micrograms/cubic meter (LC),None,1,100,29.4,38.6,7,87,Sacramento-Del Paso Manor,2701 Del Paso Rd,California,Sacramento,Sacramento,Sacramento-Roseville-Folsom CA,2024-12-15
48,201,1034,88101,3,29.7532,-95.3677,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,12.4,15.8,11,52,Houston-Croquet St,5319 Croquet St,Texas,Harris,Houston,Houston-The Woodlands-Sugar Land TX,2024-02-01
48,201,1034,88101,3,29.7532,-95.3677,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,16.2,21.4,13,60,Houston-Croquet St,5319 Croquet St,Texas,Harris,Houston,Houston-The Woodlands-Sugar Land TX,2024-09-01
48,453,1010,88101,3,30.2672,-97.7431,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-06-10,Micrograms/cubic meter (LC),None,1,100,8.3,10.9,15,35,Austin-Oak Hill,7208 Peaceful Hill Ln,Texas,Travis,Austin,Austin-Round Rock-Georgetown TX,2024-06-25
48,113,1069,88101,3,32.7767,-96.7970,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,18.7,24.3,13,65,Dallas-Hinton Street,4104 Hinton St,Texas,Dallas,Dallas,Dallas-Fort Worth-Arlington TX,2024-09-01
36,61,128,88101,3,40.7128,-74.0060,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,13.2,17.4,10,53,New York-Division Street,116 Division St,New York,New York,New York,New York-Newark-Jersey City NY-NJ-PA,2024-02-01
36,61,128,88101,3,40.7128,-74.0060,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,19.3,25.7,12,68,New York-Division Street,116 Division St,New York,New York,New York,New York-Newark-Jersey City NY-NJ-PA,2024-09-01
53,33,30,88101,3,47.5486,-122.0534,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,7.8,10.4,9,33,Seattle-Beacon Hill,3005 S Oregon St,Washington,King,Seattle,Seattle-Tacoma-Bellevue WA,2024-02-01
53,33,30,88101,3,47.5486,-122.0534,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,44.2,62.8,11,124,Seattle-Beacon Hill,3005 S Oregon St,Washington,King,Seattle,Seattle-Tacoma-Bellevue WA,2024-09-01
8,31,7,88101,3,39.7392,-104.9903,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,17.3,22.6,10,63,Denver-CAMP,2105 Broadway,Colorado,Denver,Denver,Denver-Aurora-Lakewood CO,2024-02-01
8,31,7,88101,3,39.7392,-104.9903,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,24.7,33.1,13,80,Denver-CAMP,2105 Broadway,Colorado,Denver,Denver,Denver-Aurora-Lakewood CO,2024-09-01
12,86,22,88101,3,25.7617,-80.1918,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,6.8,9.1,10,29,Miami-Douglas Road,4175 NW 2nd Ave,Florida,Miami-Dade,Miami,Miami-Fort Lauderdale-Pompano Beach FL,2024-02-01
12,86,22,88101,3,25.7617,-80.1918,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,9.4,12.8,12,40,Miami-Douglas Road,4175 NW 2nd Ave,Florida,Miami-Dade,Miami,Miami-Fort Lauderdale-Pompano Beach FL,2024-09-01
17,31,76,88101,3,41.8781,-87.6298,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,14.7,19.3,11,56,Chicago-Kedzie,2800 S Kedzie Ave,Illinois,Cook,Chicago,Chicago-Naperville-Elgin IL-IN-WI,2024-02-01
17,31,76,88101,3,41.8781,-87.6298,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,21.6,28.4,13,73,Chicago-Kedzie,2800 S Kedzie Ave,Illinois,Cook,Chicago,Chicago-Naperville-Elgin IL-IN-WI,2024-09-01
4,13,3002,88101,3,33.4484,-112.0740,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-01-15,Micrograms/cubic meter (LC),None,1,100,11.4,15.1,10,48,Phoenix-Central,1645 E Roosevelt St,Arizona,Maricopa,Phoenix,Phoenix-Mesa-Chandler AZ,2024-02-01
4,13,3002,88101,3,33.4484,-112.0740,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,23.4,31.2,13,77,Phoenix-Central,1645 E Roosevelt St,Arizona,Maricopa,Phoenix,Phoenix-Mesa-Chandler AZ,2024-09-01
41,51,80,88101,3,45.5051,-122.6750,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,52.3,74.6,11,147,Portland-SE Lafayette,3221 SE Lafayette St,Oregon,Multnomah,Portland,Portland-Vancouver-Hillsboro OR-WA,2024-09-01
26,163,3,88101,3,42.3314,-83.0458,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,16.8,22.1,13,62,Detroit-Linwood,1600 W Fort St,Michigan,Wayne,Detroit,Detroit-Warren-Dearborn MI,2024-09-01
32,3,1501,88101,3,36.1699,-115.1398,WGS84,PM2.5 - Local Conditions,24 HOUR,PM25 24-hour 2012,2024-08-15,Micrograms/cubic meter (LC),None,1,100,18.4,24.2,13,65,Las Vegas-Airport,5757 Wayne Newton Blvd,Nevada,Clark,Las Vegas,Las Vegas-Henderson-Paradise NV,2024-09-01"""

# --- Option 1: Read directly from the cloned repo (works when running from a Git Folder) ---
def _csv_from_repo():
    notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    # notebook_path is like: /Repos/user@email.com/ucsd-databricks-hackathon-workshop/notebooks/01_ingest_data
    repo_root = os.path.dirname(os.path.dirname(notebook_path))
    csv_path = f"/Workspace{repo_root}/data/epa_pm25_sample.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            return f.read()
    return None

# --- Option 2: Fetch from GitHub (fallback if not running from a Git Folder) ---
def _csv_from_github():
    url = "https://raw.githubusercontent.com/anjana-sriram_data/ucsd-databricks-hackathon-workshop/main/data/epa_pm25_sample.csv"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.text

# Try each option in order; all return the CSV as a string for in-memory parsing
print("Loading EPA PM2.5 sample data...")
csv_content, source = None, None

try:
    csv_content = _csv_from_repo()
    if csv_content:
        source = "repo files (Git Folder)"
except Exception:
    pass

if not csv_content:
    try:
        csv_content = _csv_from_github()
        source = "GitHub"
    except Exception:
        pass

if not csv_content:
    csv_content = _INLINE_CSV
    source = "inline data (fallback)"

# Parse in-memory with pandas, then convert to Spark — no temp files, works on serverless
epa_df = spark.createDataFrame(pd.read_csv(io.StringIO(csv_content)))

print(f"Loaded from: {source}")
print(f"Total rows: {epa_df.count()}")
print(f"Columns: {len(epa_df.columns)}")
display(epa_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Select the columns we care about

# COMMAND ----------

# Rename columns to simpler names. .alias('date') is PySpark's version of SQL's AS date
epa_clean = epa_df.select(
    col("Date Local").alias("date"),
    col("State Name").alias("state"),
    col("County Name").alias("county"),
    col("City Name").alias("city"),
    col("Latitude").alias("latitude"),
    col("Longitude").alias("longitude"),
    col("Arithmetic Mean").alias("pm25_mean"),
    col("AQI").alias("aqi"),
    col("Local Site Name").alias("site_name"),
)

display(epa_clean)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Save as Delta Tables
# MAGIC
# MAGIC Delta Lake is the storage format of choice on Databricks. It gives you:
# MAGIC - ACID transactions
# MAGIC - Schema enforcement
# MAGIC - Time travel (query previous versions)
# MAGIC - Fast reads/writes

# COMMAND ----------

# DBTITLE 1,Cell 16
# MAGIC %sql
# MAGIC -- Make sure our workshop schema exists
# MAGIC CREATE SCHEMA IF NOT EXISTS IDENTIFIER(CONCAT(:catalog, '.', :schema));

# COMMAND ----------

# DBTITLE 1,Cell 17
# Save as Unity Catalog managed tables (recommended on Free Edition)
earthquakes_df.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.earthquakes")
print("Saved earthquakes as managed table")

epa_clean.write.mode("overwrite").saveAsTable(f"{CATALOG}.{SCHEMA}.epa_air_quality")
print("Saved EPA air quality as managed table")

# COMMAND ----------

# MAGIC %md
# MAGIC > **SQL equivalent:** `CREATE TABLE <catalog>.<schema>.earthquakes AS SELECT * FROM ...`

# COMMAND ----------

# DBTITLE 1,Cell 19
# Verify we can read them back
eq_table = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")
epa_table = spark.table(f"{CATALOG}.{SCHEMA}.epa_air_quality")

print(f"Earthquakes: {eq_table.count()} rows")
print(f"EPA Air Quality: {epa_table.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Takeaways
# MAGIC
# MAGIC - **No cloud storage needed** — you can pull data directly from APIs in notebooks
# MAGIC - **GeoJSON, CSV, JSON** — Spark can read almost any format
# MAGIC - **Delta Lake** — always save your processed data as Delta for best performance
# MAGIC - **`display()`** — gives you interactive tables, much better than `.show()`
# MAGIC
# MAGIC ### Where to find more data for your hackathon:
# MAGIC | Source | URL | Data Type |
# MAGIC |--------|-----|-----------|
# MAGIC | USGS | earthquake.usgs.gov | Earthquakes, real-time |
# MAGIC | EPA AQS | aqs.epa.gov | Air quality, PM2.5, ozone |
# MAGIC | NOAA | ncdc.noaa.gov | Weather, climate, storms |
# MAGIC | NASA Earthdata | earthdata.nasa.gov | Satellite, atmospheric |
# MAGIC | OpenMeteo | open-meteo.com | Weather forecasts (free API) |
# MAGIC
# MAGIC ➡️ Next up: [02_transform]($./02_transform) — we'll clean and transform this data!

# COMMAND ----------


