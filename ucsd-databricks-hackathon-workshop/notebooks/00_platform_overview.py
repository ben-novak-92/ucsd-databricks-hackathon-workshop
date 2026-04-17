# Databricks notebook source
# MAGIC %md
# MAGIC # Module 0: Platform Overview & Setup
# MAGIC
# MAGIC Welcome to the Databricks Hackathon Workshop! In this notebook, we'll:
# MAGIC 1. Tour the Databricks workspace
# MAGIC 2. Understand the key components (serverless compute, notebooks, Unity Catalog)
# MAGIC 3. Run your first Spark job
# MAGIC 4. Learn how to collaborate using notebooks
# MAGIC
# MAGIC > **Note:** We're using Databricks **Free Edition** (not the retired Community Edition).
# MAGIC > Free Edition uses serverless compute and includes Unity Catalog, AI/BI Dashboards, and Foundation Model APIs.

# COMMAND ----------

# MAGIC %md
# MAGIC ## What You'll Need to Know
# MAGIC
# MAGIC This workshop uses **Python** and **SQL**. If you're more comfortable with SQL, don't worry -- we show SQL alternatives throughout. If you're a Python pro, you'll feel right at home with PySpark (it's like pandas but distributed).

# COMMAND ----------

# MAGIC %md
# MAGIC ## What is Databricks?
# MAGIC
# MAGIC Databricks is a unified analytics platform built on Apache Spark.
# MAGIC
# MAGIC > **What is Apache Spark?** Apache Spark is an engine for processing large datasets across many machines in parallel -- think of it as Excel on steroids, able to handle millions of rows.
# MAGIC
# MAGIC Think of Databricks as:
# MAGIC - **A notebook environment** (like Jupyter, but with superpowers)
# MAGIC - **A compute engine** (Spark clusters that process data in parallel)
# MAGIC - **A data lake** (Delta Lake for reliable storage)
# MAGIC - **An ML platform** (MLflow for experiment tracking)
# MAGIC
# MAGIC ### Key Concepts
# MAGIC | Concept | What It Does | Analogy |
# MAGIC |---------|-------------|---------|
# MAGIC | Serverless Compute | Runs your code (auto-managed). You don't need to set up or manage any servers -- Databricks handles it automatically when you run code. | Google Colab's runtime, but Spark-powered |
# MAGIC | Notebook | Where you write code | Google Colab / Jupyter |
# MAGIC | Unity Catalog | Governance & data management | A catalog of all your tables, models, and files |
# MAGIC | Volumes | File storage in Unity Catalog -- where you upload and access data files (CSVs, images, etc.) | Google Drive for data (replaces old DBFS) |
# MAGIC | Delta Lake | Storage format | A file format like CSV, but with built-in versioning, error protection, and speed |
# MAGIC | MLflow | ML experiment tracking | Weights & Biases |
# MAGIC | AI/BI Dashboards | Interactive dashboards + natural language queries | Tableau + ChatGPT |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Your First Spark Job
# MAGIC
# MAGIC Let's verify everything is working. Run the cell below — it creates a simple DataFrame using Spark.

# COMMAND ----------

# MAGIC %md
# MAGIC > **What is `spark`?** In Databricks, `spark` is a pre-loaded object that lets you create distributed DataFrames -- similar to pandas DataFrames, but designed for much larger datasets. You don't need to import anything; `spark` is always available in every notebook.

# COMMAND ----------

# Create a simple DataFrame
data = [
    ("San Francisco", 37.7749, -122.4194, 15.2),
    ("New York", 40.7128, -74.0060, 12.8),
    ("Chicago", 41.8781, -87.6298, 8.5),
    ("Austin", 30.2672, -97.7431, 25.1),
    ("Seattle", 47.6062, -122.3321, 10.3),
]

columns = ["city", "latitude", "longitude", "temp_celsius"]

df = spark.createDataFrame(data, columns)
df.show()

# COMMAND ----------

# MAGIC %md
# MAGIC If you see a table above — congratulations, Spark is running! 🎉
# MAGIC
# MAGIC Notice that `spark` is available automatically in Databricks notebooks. No imports needed.

# COMMAND ----------

# You can also use SQL directly
# Register the DataFrame as a temporary SQL table so we can query it with SQL in the next cell
df.createOrReplaceTempView("cities")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Query the data with SQL
# MAGIC SELECT city, temp_celsius,
# MAGIC        CASE WHEN temp_celsius > 20 THEN 'Warm'
# MAGIC             WHEN temp_celsius > 10 THEN 'Mild'
# MAGIC             ELSE 'Cold'
# MAGIC        END as category
# MAGIC FROM cities
# MAGIC ORDER BY temp_celsius DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Working with Unity Catalog & Volumes
# MAGIC
# MAGIC On Free Edition, your data lives in **Unity Catalog**. Tables are organized as:
# MAGIC `catalog.schema.table` (three-level namespace).
# MAGIC
# MAGIC **Volumes** are where you store files (CSVs, images, models, etc.) — think of them as
# MAGIC managed folders inside Unity Catalog.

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

# MAGIC %sql
# MAGIC -- See what catalogs you have access to
# MAGIC SHOW CATALOGS

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Create a schema for our workshop
# MAGIC CREATE SCHEMA IF NOT EXISTS IDENTIFIER(CONCAT(:catalog, '.', :schema));

# COMMAND ----------

# MAGIC %sql
# MAGIC     
# MAGIC -- Create a Volume to store files (replaces DBFS)
# MAGIC CREATE VOLUME IF NOT EXISTS IDENTIFIER(CONCAT(:catalog, '.', :schema, '.data'));

# COMMAND ----------

# dbutils is a Databricks utility for browsing files and managing your workspace
# You can browse Volumes with dbutils
display(dbutils.fs.ls(f"/Volumes/{CATALOG}/{SCHEMA}/data/"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tips for the Hackathon
# MAGIC
# MAGIC 1. **Use `display()` instead of `.show()`** — it gives you nicer tables and built-in charts
# MAGIC 2. **Magic commands**: `%sql`, `%md`, `%python` let you switch languages per cell (note: Scala/R not available on Free Edition)
# MAGIC 3. **Keyboard shortcuts**: `Shift+Enter` runs a cell, `Ctrl+Shift+-` splits a cell
# MAGIC 4. **Collaboration**: Share notebooks via workspace or link — great for team hackathons
# MAGIC
# MAGIC ➡️ Next up: [01_ingest_data]($./01_ingest_data) — we'll pull real atmospheric data!
