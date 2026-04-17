# Databricks notebook source

# MAGIC %md
# MAGIC # Appendix: Local IDE Setup for Hackathon Day
# MAGIC
# MAGIC This appendix is optional — the entire workshop runs fine in the Databricks browser UI.
# MAGIC But if you want to write code locally in **Cursor** or **VS Code** and sync it to Databricks,
# MAGIC this notebook walks you through the full setup.
# MAGIC
# MAGIC **Why bother?** On hackathon day, you'll likely be:
# MAGIC - Writing a lot of code fast
# MAGIC - Using AI assistance (Cursor, Claude Code) to move quickly
# MAGIC - Collaborating with teammates via git
# MAGIC
# MAGIC A local IDE gives you better autocomplete, AI-assisted coding, and git integration —
# MAGIC all things that matter when you're building under time pressure.
# MAGIC
# MAGIC **What you'll set up:**
# MAGIC 1. Databricks CLI — the command-line tool to interact with your workspace
# MAGIC 2. Cursor — VS Code-based IDE with built-in AI, plus the Databricks extension
# MAGIC 3. Claude Code — AI pair programmer that works directly in your terminal
# MAGIC 4. A hackathon-day workflow that ties everything together

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prerequisites
# MAGIC
# MAGIC Before starting, make sure you have:
# MAGIC - A Databricks Free Edition account (you already have this from the workshop)
# MAGIC - Python 3.8+ installed locally (`python3 --version` to check)
# MAGIC - [Homebrew](https://brew.sh) installed if you're on Mac (recommended)
# MAGIC
# MAGIC > **Windows users:** All commands below work in PowerShell or Windows Terminal.
# MAGIC > Swap `brew install` with the Windows equivalents noted in each step.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Install the Databricks CLI
# MAGIC
# MAGIC The Databricks CLI lets you push/pull notebooks, run jobs, and manage your workspace from the terminal.
# MAGIC
# MAGIC **Mac/Linux:**
# MAGIC ```bash
# MAGIC # Install
# MAGIC brew tap databricks/tap
# MAGIC brew install databricks
# MAGIC
# MAGIC # Verify
# MAGIC databricks --version
# MAGIC ```
# MAGIC
# MAGIC **Windows:**
# MAGIC ```powershell
# MAGIC winget install Databricks.DatabricksCLI
# MAGIC ```
# MAGIC
# MAGIC **Or via pip (any OS):**
# MAGIC ```bash
# MAGIC pip install databricks-cli
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Authenticate the CLI with Your Workspace
# MAGIC
# MAGIC You need two things from your Databricks workspace:
# MAGIC - Your **workspace URL** (looks like `https://adb-XXXXXXXXXXXXXXXX.X.azuredatabricks.net` or `https://XXXXXXXX.cloud.databricks.com`)
# MAGIC - A **personal access token**
# MAGIC
# MAGIC ### Get your workspace URL
# MAGIC Look at the URL in your browser when you're logged into Databricks. Copy everything up to `.net` or `.com`.
# MAGIC
# MAGIC ### Generate a personal access token
# MAGIC 1. In Databricks, click your username (top right) → **Settings**
# MAGIC 2. Go to **Developer** → **Access tokens**
# MAGIC 3. Click **Generate new token**, give it a name like `hackathon-cli`, set expiration to 90 days
# MAGIC 4. Copy the token immediately — you won't see it again
# MAGIC
# MAGIC ### Configure the CLI
# MAGIC ```bash
# MAGIC databricks configure --token
# MAGIC # Prompts:
# MAGIC # Databricks Host: https://your-workspace-url.azuredatabricks.net
# MAGIC # Token: dapi...your-token-here...
# MAGIC ```
# MAGIC
# MAGIC ### Test it
# MAGIC ```bash
# MAGIC databricks workspace list /
# MAGIC # Should list folders in your workspace — if you see output, you're connected!
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Set Up Cursor with the Databricks Extension
# MAGIC
# MAGIC [Cursor](https://cursor.com) is a VS Code fork with built-in AI. The Databricks extension
# MAGIC works natively inside it.
# MAGIC
# MAGIC ### Install Cursor
# MAGIC Download from [cursor.com](https://cursor.com) and install like any app.
# MAGIC
# MAGIC ### Install the Databricks extension
# MAGIC 1. Open Cursor
# MAGIC 2. Press `Cmd+Shift+X` (Mac) or `Ctrl+Shift+X` (Windows) to open Extensions
# MAGIC 3. Search for **"Databricks"** and install the official extension by Databricks
# MAGIC 4. Reload Cursor when prompted
# MAGIC
# MAGIC ### Connect the extension to your workspace
# MAGIC 1. Click the Databricks icon in the left sidebar (looks like a triangle)
# MAGIC 2. Click **Configure Workspace**
# MAGIC 3. Select **"Use token authentication"**
# MAGIC 4. Enter your workspace URL and the same token you used in Step 2
# MAGIC 5. Once connected, you'll see your clusters, notebooks, and files in the sidebar
# MAGIC
# MAGIC ### Sync a notebook to edit locally
# MAGIC ```bash
# MAGIC # Export a notebook from Databricks to your local machine
# MAGIC databricks workspace export /Users/your-email@example.com/notebooks/01_ingest_data \
# MAGIC   --format SOURCE \
# MAGIC   -o notebooks/01_ingest_data.py
# MAGIC
# MAGIC # After editing locally, push it back up
# MAGIC databricks workspace import notebooks/01_ingest_data.py \
# MAGIC   /Users/your-email@example.com/notebooks/01_ingest_data \
# MAGIC   --format SOURCE \
# MAGIC   --overwrite
# MAGIC ```
# MAGIC
# MAGIC > **Tip:** The Databricks extension in Cursor also has a **Sync** button in the sidebar
# MAGIC > that does this automatically when you save — no CLI commands needed once configured.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Set Up Claude Code (AI Pair Programmer in the Terminal)
# MAGIC
# MAGIC Claude Code is Anthropic's AI coding tool that runs in your terminal. It reads your code,
# MAGIC understands context across files, and can write, edit, and explain code through conversation.
# MAGIC
# MAGIC ### Install Claude Code
# MAGIC ```bash
# MAGIC # Requires Node.js 18+ — check with: node --version
# MAGIC # If you need Node.js: brew install node
# MAGIC
# MAGIC npm install -g @anthropic-ai/claude-code
# MAGIC ```
# MAGIC
# MAGIC ### Start Claude Code in your project
# MAGIC ```bash
# MAGIC cd your-hackathon-project/
# MAGIC claude
# MAGIC ```
# MAGIC
# MAGIC This opens an interactive session where you can chat with Claude about your code.
# MAGIC It can see all files in your directory and make edits directly.
# MAGIC
# MAGIC ### Useful Claude Code prompts for hackathon day
# MAGIC ```
# MAGIC # Understand existing code
# MAGIC "Explain what this notebook does and what tables it creates"
# MAGIC
# MAGIC # Write new code
# MAGIC "Add a cell that joins the earthquakes table with the EPA data on the nearest monitoring station"
# MAGIC
# MAGIC # Debug errors
# MAGIC "I'm getting AnalysisException: Table not found. Here's the error: [paste error]"
# MAGIC
# MAGIC # Speed up analysis
# MAGIC "Write a PySpark query to find the top 10 most polluted cities and their average AQI by month"
# MAGIC
# MAGIC # Prepare for judges
# MAGIC "Help me write a 2-minute explanation of our data pipeline for a non-technical judge"
# MAGIC ```
# MAGIC
# MAGIC > **Free tier:** Claude Code requires an Anthropic API key or Claude.ai subscription.
# MAGIC > Check [claude.ai](https://claude.ai) for current free tier availability.
# MAGIC > Even without it, Cursor's built-in AI (free tier available) covers most use cases.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Clone the Workshop Repo Locally
# MAGIC
# MAGIC Having the repo locally lets you use git for version control and collaborate with teammates.
# MAGIC
# MAGIC ```bash
# MAGIC # Clone the workshop repo
# MAGIC git clone https://github.com/anjana-sriram_data/ucsd-databricks-hackathon-workshop.git
# MAGIC cd ucsd-databricks-hackathon-workshop
# MAGIC
# MAGIC # Open in Cursor
# MAGIC cursor .
# MAGIC ```
# MAGIC
# MAGIC ### For your own hackathon project
# MAGIC ```bash
# MAGIC # Create a new repo for your team's project
# MAGIC gh repo create my-hackathon-project --private --clone
# MAGIC cd my-hackathon-project
# MAGIC
# MAGIC # Invite teammates
# MAGIC gh repo add-collaborator teammate-github-username
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hackathon Day Workflow
# MAGIC
# MAGIC Here's the recommended flow for building efficiently on hackathon day:
# MAGIC
# MAGIC ```
# MAGIC ┌─────────────────────────────────────────────────────────────────┐
# MAGIC │                    HACKATHON DAY WORKFLOW                       │
# MAGIC ├─────────────────────────────────────────────────────────────────┤
# MAGIC │                                                                 │
# MAGIC │  1. PLAN (15 min)                                               │
# MAGIC │     Chat with Claude Code: "We have [dataset]. We want to       │
# MAGIC │     build [idea]. Suggest a notebook structure."                │
# MAGIC │                                                                 │
# MAGIC │  2. BUILD (most of the day)                                     │
# MAGIC │     Write notebooks locally in Cursor with AI assistance        │
# MAGIC │     → Push to Databricks workspace with CLI or extension sync   │
# MAGIC │     → Run in Databricks, copy errors back to Cursor/Claude      │
# MAGIC │     → Repeat                                                    │
# MAGIC │                                                                 │
# MAGIC │  3. VISUALIZE (1-2 hours before demo)                          │
# MAGIC │     Build AI/BI Dashboard from your Delta tables                │
# MAGIC │     Set up a Genie Space for live Q&A during judging            │
# MAGIC │                                                                 │
# MAGIC │  4. DEMO                                                        │
# MAGIC │     Run the final notebook end-to-end (show the pipeline)       │
# MAGIC │     Show the dashboard (polished visuals)                       │
# MAGIC │     Use Genie to answer judge questions live                    │
# MAGIC │                                                                 │
# MAGIC └─────────────────────────────────────────────────────────────────┘
# MAGIC ```
# MAGIC
# MAGIC ### Quick reference: most-used CLI commands
# MAGIC
# MAGIC | Task | Command |
# MAGIC |------|---------|
# MAGIC | List workspace files | `databricks workspace list /Users/you@email.com/` |
# MAGIC | Push notebook to workspace | `databricks workspace import notebook.py /path/in/workspace --format SOURCE --overwrite` |
# MAGIC | Pull notebook from workspace | `databricks workspace export /path/in/workspace --format SOURCE -o local_file.py` |
# MAGIC | List running clusters | `databricks clusters list` |
# MAGIC | Run a job | `databricks jobs run-now --job-id <id>` |
# MAGIC | Check job status | `databricks runs get --run-id <id>` |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Troubleshooting
# MAGIC
# MAGIC **"Authentication error" when running CLI commands**
# MAGIC - Re-run `databricks configure --token` with a fresh token
# MAGIC - Make sure you copied the token correctly (no extra spaces)
# MAGIC
# MAGIC **Databricks extension not connecting in Cursor**
# MAGIC - Check that your workspace URL doesn't have a trailing slash
# MAGIC - Try regenerating your token — old tokens sometimes have permission issues
# MAGIC
# MAGIC **"Cannot import databricks.sdk" or similar in local Python**
# MAGIC - The notebooks run on Databricks' managed Python environment, not your local one
# MAGIC - For local testing, install: `pip install databricks-connect pyspark`
# MAGIC - Databricks Connect links your local Spark session to the remote cluster
# MAGIC
# MAGIC **Notebook changes not showing up after sync**
# MAGIC - In Databricks, click the three dots on the notebook → **Revert to latest version**
# MAGIC - Or close and reopen the notebook tab
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC **You're all set!** On hackathon day, the browser UI is always your fallback —
# MAGIC the local IDE setup just makes you faster. Good luck!
