# Databricks notebook source
# MAGIC %md
# MAGIC # Module 5: Visualization & Dashboards
# MAGIC
# MAGIC Let's visualize our earthquake and air quality data with interactive maps and charts.
# MAGIC
# MAGIC **What You'll Learn:**
# MAGIC - Built-in Databricks `display()` charts
# MAGIC - Interactive maps with Folium
# MAGIC - Rich plots with Plotly
# MAGIC - Creating AI/BI Dashboards (available on Free Edition!)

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

# MAGIC %pip install folium plotly  # Uncomment if not already installed

# COMMAND ----------

# MAGIC %md
# MAGIC > **Libraries we're using:**
# MAGIC > - **Folium** creates interactive maps (you can zoom, click markers, etc.) using a JavaScript library called Leaflet
# MAGIC > - **Plotly** creates interactive charts (hover for details, zoom, filter) -- much richer than static matplotlib plots
# MAGIC > - Both render directly in your notebook. No extra setup needed.

# COMMAND ----------

import folium
from folium.plugins import HeatMap, MarkerCluster
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# COMMAND ----------

# Load data
earthquakes = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes").toPandas()
air_quality = spark.table(f"{CATALOG}.{SCHEMA}.epa_air_quality").toPandas()
# .toPandas() converts Spark DataFrames to pandas so Folium and Plotly can use them
# (these visualization libraries work with pandas, not Spark)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Built-in Databricks Visualizations
# MAGIC
# MAGIC The simplest approach — just use `display()` and click the chart icon.

# COMMAND ----------

# display() gives you interactive tables + chart builder
eq_spark = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")

# This groups by tsunami flag, then computes the average magnitude and count per group
# The dictionary syntax {"magnitude": "avg", "*": "count"} is a PySpark shorthand
# Try clicking the "+" button below the table, then select "Visualization"
display(
    eq_spark.groupBy("tsunami")
    .agg({"magnitude": "avg", "*": "count"})
    .withColumnRenamed("avg(magnitude)", "avg_magnitude")
    .withColumnRenamed("count(1)", "count")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Interactive Earthquake Map with Folium
# MAGIC
# MAGIC Folium creates Leaflet.js maps directly in the notebook — perfect for geospatial data.

# COMMAND ----------

# Create base map centered on the Pacific Ring of Fire
m = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB dark_matter")

# Add earthquake markers with color coding
marker_cluster = MarkerCluster().add_to(m)

# .iterrows() loops through each row one at a time -- we add one map marker per earthquake
for _, row in earthquakes.iterrows():
    # Color by magnitude
    if row["magnitude"] >= 7:
        color = "red"
    elif row["magnitude"] >= 6:
        color = "orange"
    elif row["magnitude"] >= 5:
        color = "yellow"
    else:
        color = "green"

    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=row["magnitude"] * 2,
        popup=f"<b>M{row['magnitude']}</b><br>{row['place']}<br>Depth: {row['depth_km']:.0f}km",
        color=color,
        fill=True,
        fill_opacity=0.7,
    ).add_to(marker_cluster)

# Display the map
# displayHTML() is a Databricks function that renders raw HTML in the notebook
# Folium generates HTML maps, so we use this to display them
displayHTML(m._repr_html_())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Earthquake Heatmap

# COMMAND ----------

# Heatmap weighted by magnitude
m_heat = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB positron")

heat_data = earthquakes[["latitude", "longitude", "magnitude"]].values.tolist()
HeatMap(heat_data, radius=15, blur=10, max_zoom=1).add_to(m_heat)

displayHTML(m_heat._repr_html_())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Plotly Interactive Charts

# COMMAND ----------

# MAGIC %md
# MAGIC ### Magnitude Distribution

# COMMAND ----------

fig = px.histogram(
    earthquakes,
    x="magnitude",
    nbins=30,
    title="Earthquake Magnitude Distribution (Last 30 Days)",
    labels={"magnitude": "Magnitude", "count": "Count"},
    color_discrete_sequence=["#FF6B35"],
)
fig.update_layout(template="plotly_dark")
fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Magnitude vs Depth (Scatter)

# COMMAND ----------

fig = px.scatter(
    earthquakes,
    x="depth_km",
    y="magnitude",
    color="magnitude",
    size="magnitude",
    hover_data=["place"],
    title="Earthquake Depth vs Magnitude",
    labels={"depth_km": "Depth (km)", "magnitude": "Magnitude"},
    color_continuous_scale="YlOrRd",
)
fig.update_layout(template="plotly_dark")
fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3D Globe Visualization

# COMMAND ----------

fig = px.scatter_geo(
    earthquakes,
    lat="latitude",
    lon="longitude",
    size="magnitude",
    color="magnitude",
    hover_name="place",
    projection="orthographic",
    title="Global Earthquake Activity",
    color_continuous_scale="Inferno",
    size_max=15,
)
fig.update_layout(template="plotly_dark", height=600)
fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Air Quality Visualizations

# COMMAND ----------

# AQI by state — top 15
if len(air_quality) > 0:
    state_avg = (
        air_quality.groupby("state")["aqi"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    fig = px.bar(
        state_avg,
        x="state",
        y="aqi",
        title="Average AQI by State (Top 15)",
        labels={"aqi": "Average AQI", "state": "State"},
        color="aqi",
        color_continuous_scale="RdYlGn_r",
    )
    fig.update_layout(template="plotly_dark")
    fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Air Quality Station Map

# COMMAND ----------

if len(air_quality) > 0:
    # Sample stations for performance
    stations = (
        air_quality.groupby(["latitude", "longitude", "city", "state"])
        .agg({"aqi": "mean", "pm25_mean": "mean"})
        .reset_index()
        .dropna(subset=["latitude", "longitude"])
        .head(500)
    )

    # Note: scatter_mapbox uses the free "carto-darkmatter" basemap. If the map doesn't render,
    # try changing mapbox_style to "open-street-map" which doesn't require any token.
    fig = px.scatter_mapbox(
        stations,
        lat="latitude",
        lon="longitude",
        color="aqi",
        size="pm25_mean",
        hover_name="city",
        hover_data=["state", "aqi", "pm25_mean"],
        title="EPA Air Quality Monitoring Stations",
        color_continuous_scale="RdYlGn_r",
        mapbox_style="carto-darkmatter",
        zoom=3,
        center={"lat": 39.8, "lon": -98.5},
        height=600,
    )
    fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. AI/BI Dashboards (Available on Free Edition!)
# MAGIC
# MAGIC Databricks Free Edition includes **AI/BI Dashboards** (formerly Lakeview) and **Genie**.
# MAGIC This is one of the most powerful features for hackathons — you can build shareable,
# MAGIC interactive dashboards backed by your data, and anyone can query them with natural language.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step-by-Step: Create Your First Dashboard
# MAGIC
# MAGIC 1. Click **"+"** in the left sidebar → **Dashboard**
# MAGIC 2. You'll see an empty canvas — this is the dashboard editor
# MAGIC 3. Click **"Data"** tab at the top → **"Add dataset"**
# MAGIC 4. Select **`main.hackathon.earthquakes`**
# MAGIC 5. Add a second dataset: **`main.hackathon.epa_air_quality`**
# MAGIC
# MAGIC Now add widgets:
# MAGIC
# MAGIC #### Widget 1: Earthquake Count by Severity
# MAGIC - Click **"Add a widget"** → **"Visualization"**
# MAGIC - Dataset: `main.hackathon.earthquakes`
# MAGIC - Write this query:
# MAGIC ```sql
# MAGIC SELECT
# MAGIC   CASE
# MAGIC     WHEN magnitude >= 7 THEN 'Major (7+)'
# MAGIC     WHEN magnitude >= 6 THEN 'Strong (6-7)'
# MAGIC     WHEN magnitude >= 5 THEN 'Moderate (5-6)'
# MAGIC     ELSE 'Light (4.5-5)'
# MAGIC   END as severity,
# MAGIC   COUNT(*) as count
# MAGIC FROM main.hackathon.earthquakes
# MAGIC GROUP BY severity
# MAGIC ORDER BY count DESC
# MAGIC ```
# MAGIC - Choose **Bar chart** visualization
# MAGIC
# MAGIC #### Widget 2: Top 10 Strongest Earthquakes
# MAGIC - Add another widget with:
# MAGIC ```sql
# MAGIC SELECT place, magnitude, depth_km, timestamp
# MAGIC FROM main.hackathon.earthquakes
# MAGIC ORDER BY magnitude DESC
# MAGIC LIMIT 10
# MAGIC ```
# MAGIC - Choose **Table** visualization
# MAGIC
# MAGIC #### Widget 3: Earthquake Timeline
# MAGIC - Add another widget with:
# MAGIC ```sql
# MAGIC SELECT DATE(timestamp) as date, COUNT(*) as daily_count, AVG(magnitude) as avg_magnitude
# MAGIC FROM main.hackathon.earthquakes
# MAGIC GROUP BY date
# MAGIC ORDER BY date
# MAGIC ```
# MAGIC - Choose **Line chart** visualization
# MAGIC
# MAGIC > **Notice that AI/BI Dashboards use SQL.** This is where students who prefer SQL over Python
# MAGIC > can really shine! All the PySpark transformation work from earlier notebooks ultimately produces
# MAGIC > tables that you query with plain SQL in dashboards.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Genie: Natural Language Data Exploration
# MAGIC
# MAGIC **Genie** is Databricks' AI-powered natural language interface. It lets anyone —
# MAGIC including non-technical hackathon teammates — explore data by asking questions in plain English.
# MAGIC
# MAGIC #### How to use Genie:
# MAGIC 1. In the left sidebar, click **"Genie"** (or find it in the **"+"** menu)
# MAGIC 2. Create a new **Genie Space**
# MAGIC 3. Add your tables: `<catalog>.<schema>.earthquakes` and `<catalog>.<schema>.epa_air_quality`
# MAGIC 4. Start asking questions!
# MAGIC
# MAGIC #### Try these questions with Genie:
# MAGIC
# MAGIC **Earthquake data:**
# MAGIC - "How many earthquakes were there in the last 30 days?"
# MAGIC - "Show the 5 strongest earthquakes and where they occurred"
# MAGIC - "What's the average depth of earthquakes by magnitude range?"
# MAGIC - "Were there any tsunami warnings? If so, where?"
# MAGIC - "Compare earthquake activity near Japan vs South America"
# MAGIC
# MAGIC **Air quality data:**
# MAGIC - "Which state has the worst air quality?"
# MAGIC - "Show me cities where AQI exceeded 100"
# MAGIC - "What's the average PM2.5 by state?"
# MAGIC - "Plot daily AQI trends for California"
# MAGIC
# MAGIC **Cross-dataset (if both loaded):**
# MAGIC - "Are there any locations that appear in both the earthquake and air quality data?"
# MAGIC
# MAGIC #### What makes Genie powerful:
# MAGIC - It **generates SQL** from your question and runs it against your tables
# MAGIC - You can **see the SQL** it wrote — great for learning!
# MAGIC - It understands your **table schema** and column meanings
# MAGIC - You can **pin results** to dashboards directly from Genie
# MAGIC - Non-technical teammates can explore data without writing code
# MAGIC
# MAGIC > **Genie is especially powerful for team members who prefer not to code** -- you can explore
# MAGIC > the same data as the programmers, just by typing questions in English. Genie writes the SQL for you!

# COMMAND ----------

# MAGIC %md
# MAGIC ### Why This Matters for Hackathons
# MAGIC
# MAGIC | Feature | Hackathon Benefit |
# MAGIC |---------|-------------------|
# MAGIC | **AI/BI Dashboards** | Build a polished demo to show judges — no slides needed |
# MAGIC | **Genie** | Let judges explore your data themselves with natural language |
# MAGIC | **Shareable links** | Send dashboard URLs to anyone — they don't need notebooks |
# MAGIC | **Auto-refresh** | Dashboard stays current if your pipeline updates the data |
# MAGIC | **SQL under the hood** | Learn SQL by seeing what Genie generates for your questions |
# MAGIC
# MAGIC **Pro tip for your hackathon demo:** Create a dashboard with your key findings,
# MAGIC then do a live Genie demo where a judge asks a question and gets an instant answer.
# MAGIC This is much more impressive than flipping through slides.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Takeaways
# MAGIC
# MAGIC - **`display()`** — quick charts built into Databricks, great for exploration
# MAGIC - **Folium** — interactive maps perfect for geospatial data
# MAGIC - **Plotly** — publication-quality interactive charts
# MAGIC - **`displayHTML()`** — embed any HTML visualization in the notebook
# MAGIC - **AI/BI Dashboards** — create shareable dashboards with natural language (Genie)
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## You're Ready for the Hackathon!
# MAGIC
# MAGIC You now know how to:
# MAGIC 1. **Ingest** data from APIs into Unity Catalog
# MAGIC 2. **Transform** with PySpark & Delta Lake
# MAGIC 3. **Train & track** ML models with MLflow
# MAGIC 4. **Build AI agents** with tool-calling and Foundation Model APIs
# MAGIC 5. **Visualize** with Folium, Plotly, AI/BI Dashboards, and Genie
# MAGIC
# MAGIC **Hackathon demo strategy:**
# MAGIC - Use **notebooks** for your data pipeline and ML work
# MAGIC - Use **AI/BI Dashboards** for your polished presentation
# MAGIC - Use **Genie** for live Q&A with judges
# MAGIC - Use **agents** to show AI-powered data analysis
# MAGIC
# MAGIC **Go build something awesome!**
