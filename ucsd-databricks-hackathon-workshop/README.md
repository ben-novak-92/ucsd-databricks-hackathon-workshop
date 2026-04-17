# Databricks Hackathon Workshop

A hands-on workshop for university students to learn Databricks using the **free edition**. Built for hackathon prep — get from zero to productive in ~2 hours.

## What You'll Learn

| Module | Topic | Time |
|--------|-------|------|
| 00 | Platform Overview & Setup | 15 min |
| 01 | Ingesting Atmospheric Data | 20 min |
| 02 | Transformations with PySpark & Delta Lake | 25 min |
| 03 | Machine Learning with MLflow | 25 min |
| 04 | AI & Foundation Models (Databricks LLM APIs) | 20 min |
| 05 | Visualization & Dashboards | 15 min |

## Prerequisites

- A Databricks Free Edition account — [sign up here](https://www.databricks.com/try-databricks) (no credit card required)
- A web browser (Chrome recommended)
- Basic Python knowledge

## Quick Start

1. Sign up for Databricks Free Edition
2. Import this repo into your workspace: **Workspace > Repos > Add Repo** → paste the GitHub URL
3. Start with `notebooks/00_platform_overview.py`
4. Follow the notebooks in order — each one builds on the previous

## Repository Structure

```
├── notebooks/
│   ├── 00_platform_overview.py        # Platform tour & cluster setup
│   ├── 01_ingest_data.py              # Pull atmospheric/geospatial data
│   ├── 02_transform.py                # PySpark transformations & Delta Lake
│   ├── 03_ml_mlflow.py                # Train models, track with MLflow
│   ├── 04_ai_agents.py                # Foundation model APIs & AI
│   └── 05_visualize.py                # Maps, charts, and dashboards
├── data/
│   └── .gitkeep                       # Sample data goes here
├── utils/
│   └── helpers.py                     # Shared utility functions
└── README.md
```

## Dataset

We use freely available atmospheric and geospatial data (NOAA, EPA, USGS) that can be pulled directly from APIs — no cloud storage setup required.

## Free Edition Notes

This workshop runs entirely on **Databricks Free Edition** 

**What's included on Free Edition:**
- Serverless compute (auto-managed, no cluster setup)
- Unity Catalog (data governance, up to 500 tables)
- SQL Warehouses (2X-Small serverless)
- AI/BI Dashboards + Genie (natural language queries)
- Foundation Model APIs (Llama, Claude, Gemini — no external keys needed)
- MLflow experiment tracking
- Git Repos integration

**Limitations to be aware of:**
- Python and SQL only (no Scala or R)
- Spark DataFrame API only (no RDD API)
- No external cloud storage (S3/GCS) — use Unity Catalog Volumes instead
- Daily/monthly compute quotas (generous for hackathon use)
- Outbound internet restricted to trusted domains
