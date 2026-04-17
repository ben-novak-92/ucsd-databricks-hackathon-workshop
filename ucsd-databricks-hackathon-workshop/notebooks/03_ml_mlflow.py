# Databricks notebook source
# MAGIC %md
# MAGIC # Module 3: Machine Learning with MLflow
# MAGIC
# MAGIC Let's train ML models on our earthquake data and track everything with MLflow.
# MAGIC
# MAGIC **What You'll Learn:**
# MAGIC - Feature engineering for geospatial data
# MAGIC - Training models with scikit-learn and Spark ML
# MAGIC - Experiment tracking with MLflow
# MAGIC - Comparing model runs
# MAGIC
# MAGIC > **What is Machine Learning?** ML is about teaching a computer to find patterns in data and make
# MAGIC > predictions. Here, we'll try to predict earthquake magnitude based on where and how deep the
# MAGIC > earthquake occurred. We train multiple models, measure how well they predict, and track
# MAGIC > everything with MLflow so we can compare approaches.

# COMMAND ----------

# MAGIC %pip install mlflow "typing_extensions>=4.10.0"

# COMMAND ----------

# DBTITLE 1,Restart Python after pip install
dbutils.library.restartPython()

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

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Prepare the Data
# MAGIC
# MAGIC **Goal:** Predict earthquake magnitude based on location and depth features.

# COMMAND ----------

# Load enriched earthquake data
earthquakes = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")

# Convert to pandas for scikit-learn
pdf = earthquakes.toPandas()
# .toPandas() converts a Spark DataFrame (distributed across a cluster) into a regular
# pandas DataFrame (in memory). We do this because scikit-learn works with pandas/numpy, not Spark.
print(f"Dataset: {pdf.shape[0]} rows, {pdf.shape[1]} columns")
pdf.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Feature Engineering
# MAGIC
# MAGIC **Features** are the input variables we give the model. Raw data often needs to be
# MAGIC transformed into features that help the model learn. For example, we'll turn continuous
# MAGIC depth values into categories (shallow, intermediate, deep) because earthquake behavior
# MAGIC changes at different depth ranges.

# COMMAND ----------

# Features we'll use
feature_cols = ["latitude", "longitude", "depth_km"]

# Target
target_col = "magnitude"

# Drop nulls
pdf_clean = pdf[feature_cols + [target_col]].dropna()

# Add engineered features
pdf_clean["abs_latitude"] = pdf_clean["latitude"].abs()  # Distance from equator
# pd.cut() bins a continuous number into categories -- here we convert depth into Shallow/Intermediate/Deep
pdf_clean["depth_category"] = pd.cut(
    pdf_clean["depth_km"],
    bins=[0, 70, 300, 700],
    labels=[0, 1, 2]  # Shallow, Intermediate, Deep
).astype(float)

feature_cols_extended = feature_cols + ["abs_latitude", "depth_category"]

# .values converts pandas columns into numpy arrays, which is the format scikit-learn expects
X = pdf_clean[feature_cols_extended].values
y = pdf_clean[target_col].values

# COMMAND ----------

# MAGIC %md
# MAGIC We split our data into two parts: a **training set** (80%) that the model learns from,
# MAGIC and a **test set** (20%) that we hold back to evaluate how well it learned. This prevents
# MAGIC the model from just memorizing the answers.

# COMMAND ----------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Train Models with MLflow Tracking
# MAGIC
# MAGIC MLflow automatically logs your experiments in Databricks. Every run tracks:
# MAGIC - Parameters (hyperparameters)
# MAGIC - Metrics (accuracy, loss, etc.)
# MAGIC - Artifacts (model files, plots)
# MAGIC
# MAGIC We'll measure each model with three metrics:
# MAGIC - **RMSE** (Root Mean Squared Error) -- average prediction error, in the same units as magnitude. Lower is better.
# MAGIC - **MAE** (Mean Absolute Error) -- similar to RMSE but less sensitive to outliers. Lower is better.
# MAGIC - **R2** (R-squared) -- how much of the variation the model explains. 1.0 is perfect, 0.0 means no better than guessing the average.

# COMMAND ----------

# Set up the experiment
username = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{username}/hackathon-earthquake-prediction")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model 1: Random Forest

# COMMAND ----------

# The 'with mlflow.start_run(...)' block tells MLflow: "everything inside this block
# belongs to one experiment run." When the block ends, MLflow saves all the logged
# parameters, metrics, and model files together.
with mlflow.start_run(run_name="random_forest_v1"):
    # Hyperparameters are settings we choose before training (unlike model parameters,
    # which the model learns automatically). Think of them as "knobs" we can turn to tune the model.
    n_estimators = 100
    max_depth = 10

    # Log params
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("features", feature_cols_extended)

    # Train
    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    rf.fit(X_train, y_train)

    # Predict & evaluate
    y_pred = rf.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log metrics
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # Log model
    mlflow.sklearn.log_model(rf, "model")

    print(f"Random Forest — RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model 2: Gradient Boosting

# COMMAND ----------

with mlflow.start_run(run_name="gradient_boosting_v1"):
    n_estimators = 200
    max_depth = 5
    learning_rate = 0.1

    mlflow.log_param("model_type", "GradientBoosting")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("features", feature_cols_extended)

    gb = GradientBoostingRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, random_state=42
    )
    gb.fit(X_train, y_train)

    y_pred = gb.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(gb, "model")

    print(f"Gradient Boosting — RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model 3: Tuned Random Forest (more trees, deeper)

# COMMAND ----------

with mlflow.start_run(run_name="random_forest_v2_tuned"):
    n_estimators = 300
    max_depth = 20
    min_samples_split = 5

    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("min_samples_split", min_samples_split)
    mlflow.log_param("features", feature_cols_extended)

    rf2 = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=min_samples_split, random_state=42
    )
    rf2.fit(X_train, y_train)

    y_pred = rf2.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(rf2, "model")

    print(f"Tuned RF — RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC > **Note:** If the R2 scores are low, that's expected! Earthquake magnitude is notoriously
# MAGIC > difficult to predict from location and depth alone. The goal here is to learn the **MLflow
# MAGIC > workflow**, not to build a perfect model.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Compare Runs in MLflow
# MAGIC
# MAGIC Click the **Experiments** icon in the right sidebar (flask icon) to see all your runs.
# MAGIC You can compare metrics, view parameters, and even load saved models.

# COMMAND ----------

# You can also query MLflow programmatically
experiment = mlflow.get_experiment_by_name("/hackathon-workshop/earthquake-prediction")
runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
display(runs[["run_id", "params.model_type", "metrics.rmse", "metrics.mae", "metrics.r2"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Feature Importance
# MAGIC
# MAGIC Understanding which features matter most is critical for any ML project.
# MAGIC
# MAGIC > **Deep Dive (optional):** This section visualizes what the model learned. You can skip
# MAGIC > it if you're short on time -- the key takeaway is that not all inputs are equally useful.

# COMMAND ----------

import matplotlib.pyplot as plt

# Get feature importances from best model
importances = rf2.feature_importances_
feature_names = feature_cols_extended

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(feature_names, importances)
ax.set_xlabel("Feature Importance")
ax.set_title("Earthquake Magnitude Prediction — Feature Importance")
plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC Features with higher importance had more influence on the model's predictions. If `depth_km`
# MAGIC dominates, it means the model found that earthquake depth is the strongest predictor of
# MAGIC magnitude in our dataset.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Takeaways
# MAGIC
# MAGIC - **MLflow** is built into Databricks — just `import mlflow` and start logging
# MAGIC - **Log everything**: params, metrics, models, and artifacts
# MAGIC - **Compare runs** in the UI or programmatically
# MAGIC - **Feature engineering** often matters more than model choice
# MAGIC
# MAGIC ➡️ Next up: [04_ai_agents]($./04_ai_agents) — let's add AI capabilities!
