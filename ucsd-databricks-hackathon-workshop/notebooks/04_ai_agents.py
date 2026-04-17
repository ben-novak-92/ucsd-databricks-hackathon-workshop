# Databricks notebook source
# MAGIC %md
# MAGIC # Module 4: AI, Agents & Foundation Models
# MAGIC
# MAGIC In this module, we'll use foundation models and **tool-calling agents** to build
# MAGIC AI-powered data pipelines.
# MAGIC
# MAGIC **What You'll Learn:**
# MAGIC - Calling Databricks Foundation Model APIs (built into Free Edition!)
# MAGIC - Building a **tool-calling agent** that queries your data autonomously
# MAGIC - Using AI to analyze, enrich, and explain data
# MAGIC - How this connects to Mosaic AI Agent Framework in production
# MAGIC
# MAGIC > **Key terms explained:**
# MAGIC > - A **foundation model** (also called a large language model or LLM) is an AI that can understand and generate text -- like ChatGPT.
# MAGIC > - **Tool-calling** means the AI can run functions (like database queries) to get real data instead of guessing.
# MAGIC > - An **agent** is an AI that can decide on its own which tools to use and in what order to answer your question.
# MAGIC
# MAGIC > **Good news:** Databricks Free Edition includes access to Foundation Model APIs
# MAGIC > (Meta Llama, Claude, Gemini, and more) via OpenAI-compatible endpoints. No external
# MAGIC > API keys needed — just use your Databricks workspace token!

# COMMAND ----------

# MAGIC %pip install openai
# MAGIC dbutils.library.restartPython()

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
# MAGIC ## 1. Calling Foundation Models on Databricks
# MAGIC
# MAGIC Databricks provides an OpenAI-compatible API endpoint for calling hosted models.
# MAGIC This means you can use the `openai` Python SDK pointed at your Databricks workspace.
# MAGIC
# MAGIC Databricks uses the same interface (API format) as OpenAI's ChatGPT. This means we can
# MAGIC use the popular `openai` Python library, but pointed at our Databricks workspace instead
# MAGIC of OpenAI. The AI models run inside Databricks -- no OpenAI account needed.

# COMMAND ----------

import json
import pandas as pd
from openai import OpenAI

# These two lines get your Databricks login credentials automatically
# You don't need to paste any passwords or API keys
DATABRICKS_HOST = spark.conf.get("spark.databricks.workspaceUrl")
DATABRICKS_TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# Create an OpenAI-compatible client pointing to Databricks
client = OpenAI(
    api_key=DATABRICKS_TOKEN,
    base_url=f"https://{DATABRICKS_HOST}/serving-endpoints"
)

MODEL = "databricks-meta-llama-3-3-70b-instruct"

print(f"Connected to: {DATABRICKS_HOST}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Your first LLM call on Databricks

# COMMAND ----------

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful data science assistant."},
        {"role": "user", "content": "Explain what the Haversine formula is in 2 sentences, like I'm a college student."}
    ],
    max_tokens=200,
)

print(response.choices[0].message.content)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Building a Tool-Calling Agent
# MAGIC
# MAGIC An **agent** is an LLM that can use **tools** — functions it can call to get information
# MAGIC or take actions. Instead of hardcoding analysis logic, we let the LLM decide what to do.
# MAGIC
# MAGIC Our agent will have tools to:
# MAGIC 1. **Query earthquake data** via SQL
# MAGIC 2. **Get summary statistics**
# MAGIC 3. **Look up specific regions**
# MAGIC
# MAGIC The LLM decides which tools to call based on the user's question.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 1: Define the tools (functions the agent can call)

# COMMAND ----------

def run_earthquake_sql(query: str) -> str:
    """Execute a SQL query against the earthquakes table and return results as a string."""
    try:
        result = spark.sql(query)
        return result.toPandas().to_string(index=False, max_rows=20)
    except Exception as e:
        return f"SQL Error: {str(e)}"


def get_earthquake_stats() -> str:
    """Get summary statistics for the earthquake dataset."""
    df = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes").toPandas()
    total = len(df)
    avg_mag = df["magnitude"].mean()
    max_row = df.loc[df["magnitude"].idxmax()]
    m6_plus = len(df[df["magnitude"] >= 6.0])
    m7_plus = len(df[df["magnitude"] >= 7.0])
    tsunami_count = int(df["tsunami"].sum()) if "tsunami" in df.columns else 0

    return f"""Earthquake Dataset Summary (last 30 days, M4.5+):
- Total events: {total}
- Average magnitude: {avg_mag:.2f}
- Strongest: M{max_row['magnitude']} at {max_row['place']}
- Depth range: {df['depth_km'].min():.0f} - {df['depth_km'].max():.0f} km
- Events M6.0+: {m6_plus}
- Events M7.0+: {m7_plus}
- Tsunami alerts: {tsunami_count}"""


def get_region_details(region: str) -> str:
    """Get earthquake details for a specific geographic region."""
    df = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes").toPandas()
    matches = df[df["place"].str.contains(region, case=False, na=False)]
    if len(matches) == 0:
        return f"No earthquakes found matching region '{region}'"
    return f"""Earthquakes in/near '{region}': {len(matches)} events
Magnitude range: {matches['magnitude'].min():.1f} - {matches['magnitude'].max():.1f}
Average depth: {matches['depth_km'].mean():.0f} km
Details:
{matches[['place', 'magnitude', 'depth_km']].sort_values('magnitude', ascending=False).head(10).to_string(index=False)}"""

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 2: Define the tool schemas (tell the LLM what tools are available)
# MAGIC
# MAGIC This structure tells the AI what tools exist, what each tool does, and what inputs it needs.
# MAGIC Think of it as a **menu for the AI** -- it reads these descriptions to decide which tool to call.
# MAGIC
# MAGIC > **Deep Dive (optional):** You don't need to memorize this JSON format. It follows the
# MAGIC > OpenAI function-calling specification, and you can find templates online for any tool you want to add.

# COMMAND ----------

TABLE_NAME = f"{CATALOG}.{SCHEMA}.earthquakes"

tools = [
    {
        "type": "function",
        "function": {
            "name": "run_earthquake_sql",
            "description": f"Execute a SQL query against the earthquake data. The table is `{TABLE_NAME}` with columns: id, magnitude, place, tsunami, longitude, latitude, depth_km, felt, significance, timestamp, risk_score. Use this for custom data queries, aggregations, or filtering.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": f"A SQL query to run against {TABLE_NAME}"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_earthquake_stats",
            "description": "Get high-level summary statistics for the entire earthquake dataset (total count, average magnitude, strongest event, depth range, etc.)",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_region_details",
            "description": "Get earthquake details for a specific geographic region (e.g., 'Japan', 'California', 'Indonesia'). Returns matching events with magnitudes and depths.",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "string",
                        "description": "The region name to search for (e.g., 'Japan', 'Chile', 'Alaska')"
                    }
                },
                "required": ["region"]
            }
        }
    }
]

# This dictionary maps tool names (strings from the AI's response) to actual Python functions
# so we can look them up and execute them when the AI requests a tool call
tool_functions = {
    "run_earthquake_sql": lambda args: run_earthquake_sql(args["query"]),
    "get_earthquake_stats": lambda args: get_earthquake_stats(),
    "get_region_details": lambda args: get_region_details(args["region"]),
}

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 3: Build the agent loop
# MAGIC
# MAGIC The agent loop is like a conversation:
# MAGIC 1. You ask a question
# MAGIC 2. The AI reads the question and thinks: "I need data to answer this -- let me call a tool"
# MAGIC 3. The tool runs and returns results (e.g., SQL query results)
# MAGIC 4. The AI reads the results and either calls another tool or writes a final answer
# MAGIC
# MAGIC This loop repeats until the AI has enough information to respond.

# COMMAND ----------

def run_agent(user_question, verbose=True):
    """
    Run the earthquake analysis agent with tool calling.

    The LLM decides which tools to call based on the question.
    This is the same pattern used by Mosaic AI Agent Framework at scale.
    """
    messages = [
        {
            "role": "system",
            "content": """You are an earthquake data analyst agent. You have access to tools
that let you query earthquake data from the past 30 days. Use the tools to answer
the user's question accurately. Always base your answers on actual data from the tools,
not assumptions. If you need multiple pieces of information, call multiple tools."""
        },
        {"role": "user", "content": user_question}
    ]

    if verbose:
        print(f"Question: {user_question}")
        print("-" * 60)

    # Agent loop — keep going until the LLM gives a final text response
    for step in range(5):  # Max 5 tool-calling rounds
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message

        # If no tool calls, we have the final answer
        if not assistant_message.tool_calls:
            if verbose:
                print(f"\nAgent Answer:\n{assistant_message.content}")
            return assistant_message.content

        # Process tool calls
        messages.append(assistant_message)

        for tool_call in assistant_message.tool_calls:
            fn_name = tool_call.function.name
            # The AI returns tool arguments as a JSON string; json.loads converts it to a Python dict
            fn_args = json.loads(tool_call.function.arguments)

            if verbose:
                print(f"\n[Tool Call] {fn_name}({fn_args})")

            # Execute the tool
            result = tool_functions[fn_name](fn_args)

            if verbose:
                # Show first 300 chars of result
                preview = result[:300] + "..." if len(result) > 300 else result
                print(f"[Result] {preview}")

            # Send tool result back to the LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return "Agent reached maximum steps without a final answer."

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 4: Ask the agent questions!
# MAGIC
# MAGIC Watch how the agent decides which tools to use based on your question.

# COMMAND ----------

# The agent will call get_earthquake_stats for this
run_agent("Give me an overview of recent seismic activity worldwide.")

# COMMAND ----------

# MAGIC %md
# MAGIC **What just happened step by step:**
# MAGIC 1. We sent the question to the AI
# MAGIC 2. The AI decided to call `get_earthquake_stats` (it read the tool descriptions and picked the best one)
# MAGIC 3. That function queried our Delta table and returned summary numbers
# MAGIC 4. The AI read those numbers and wrote a natural-language answer
# MAGIC
# MAGIC This is the same pattern used by ChatGPT plugins, GitHub Copilot, and production AI agents!

# COMMAND ----------

# The agent will call get_region_details or run_earthquake_sql for this
run_agent("What's the earthquake situation in Japan and Indonesia? Compare them.")

# COMMAND ----------

# The agent will write and execute SQL for this
run_agent("Which 5 earthquakes had the highest risk scores, and were any near coastlines?")

# COMMAND ----------

# Complex question — the agent may chain multiple tool calls
run_agent("Are there any patterns between earthquake depth and magnitude? What about tsunami risk for shallow earthquakes?")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Try your own questions!

# COMMAND ----------

# Uncomment and modify to ask your own question:
# run_agent("Your question here")

# COMMAND ----------

# MAGIC %md
# MAGIC > **Prefer SQL?** If the agent pattern feels complex, remember that the `run_earthquake_sql`
# MAGIC > tool is doing plain SQL under the hood. You can always query the data directly with SQL
# MAGIC > in a notebook or dashboard -- that's exactly what Genie does for you automatically!

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. AI-Powered Data Enrichment
# MAGIC
# MAGIC Beyond answering questions, LLMs can **enrich your data** with knowledge they learned
# MAGIC during training. Here, we ask the model to identify which tectonic plate boundary each
# MAGIC earthquake is near -- information that isn't in our dataset but the AI knows.

# COMMAND ----------

earthquakes = spark.table(f"{CATALOG}.{SCHEMA}.earthquakes")
pdf = earthquakes.toPandas()

sample = pdf.nlargest(10, "magnitude")
places = sample["place"].tolist()

prompt = f"""For each earthquake location below, identify the likely tectonic plate boundary
or geological feature responsible. Return as a simple list with format:
"Location | Plate Boundary/Feature"

Locations:
{chr(10).join(f'- {p}' for p in places)}"""  # chr(10) is a newline -- used here because Python f-strings don't allow backslashes inside {}

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    max_tokens=500,
)

print("TECTONIC CONTEXT FOR STRONGEST EARTHQUAKES:")
print(response.choices[0].message.content)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. How This Connects to Production
# MAGIC
# MAGIC What we built is the **exact same pattern** used in production AI systems:
# MAGIC
# MAGIC | What We Did | Production Equivalent | What It Does |
# MAGIC |------------|----------------------|-------------|
# MAGIC | Tool-calling agent loop | **Mosaic AI Agent Framework** | Build production agents with monitoring and evaluation |
# MAGIC | SQL tool over Delta tables | **Genie** | Ask questions about your data in plain English (see Module 05!) |
# MAGIC | Foundation Model API calls | **Model Serving endpoints** | Deploy AI models as always-on web services |
# MAGIC | Data enrichment with LLMs | **AI Functions** (`ai_query()` in SQL) | Call AI models directly inside SQL queries |
# MAGIC
# MAGIC ### Available Models on Free Edition
# MAGIC
# MAGIC | Model | ID | Best For |
# MAGIC |-------|----|----------|
# MAGIC | Meta Llama 3.3 70B | `databricks-meta-llama-3-3-70b-instruct` | General purpose, analysis |
# MAGIC | Meta Llama 4 Maverick | `databricks-meta-llama-4-maverick` | Latest, most capable |
# MAGIC
# MAGIC All called via the same OpenAI-compatible API. Usage subject to compute quotas.
# MAGIC
# MAGIC ### Want to go further?
# MAGIC - **AI Playground** (left sidebar) — test and compare models interactively
# MAGIC - **Mosaic AI Agent Framework** — production-grade agents with evaluation and monitoring
# MAGIC - **Vector Search** — build RAG apps over your Delta tables

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Takeaways
# MAGIC
# MAGIC - **Agents = LLM + Tools** — the model decides what to call and when
# MAGIC - **Tool calling** lets the LLM query your data directly via SQL
# MAGIC - The **agent loop** pattern (call LLM → execute tools → feed results back) is the foundation of all AI agents
# MAGIC - **Foundation Model APIs** are built into Databricks — no external keys needed
# MAGIC - Everything here maps directly to **Mosaic AI Agent Framework** in production
# MAGIC
# MAGIC ➡️ Next up: [05_visualize]($./05_visualize) — dashboards, Genie, and making it visual!
