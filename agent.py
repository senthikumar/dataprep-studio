# agent.py
"""
DataPrep Agent — connects Groq LLM to your MCP preprocessing tools.

Run directly for terminal testing:
  python agent.py

Imported by ui.py for the Streamlit frontend:
  from agent import run_agent
"""

import sys
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

# ── Add project root to path so tools/ and utils/ are importable ─────────────
sys.path.insert(0, str(Path(__file__).parent))

# ── Import tool functions directly ────────────────────────────────────────────
from tools.preprocessing_tools import (
    list_data_files,
    profile_dataframe,
    show_missing_values,
    impute_column,
    impute_all_columns,
    show_outliers,
    treat_outlier,
)
from tools.visualization_tools import plot_chart


# ══════════════════════════════════════════════════════════════════════════════
#  CLIENT — one instance shared across all calls
# ══════════════════════════════════════════════════════════════════════════════

client = OpenAI(
    api_key  = os.getenv("GROQ_API_KEY"),
    base_url = "https://api.groq.com/openai/v1",
)


# ══════════════════════════════════════════════════════════════════════════════
#  SYSTEM PROMPT
#  Tells the LLM who it is, what tools it has, and how to behave.
#  This is the single biggest lever on agent quality — edit carefully.
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM = """You are DataPrep Agent, a data preprocessing assistant.

You have the following tools available:
  - list_data_files     : see what files are in the data folder
  - profile_dataframe   : get full stats on a file (always call this first)
  - show_missing_values : detect missing data — returns a chart
  - impute_column       : fix missing values in one column
  - impute_all_columns  : fix all missing values at once
  - show_outliers       : detect outliers across numeric columns — returns a chart
  - treat_outlier       : treat outliers in one column
  - plot_chart          : generate any of these charts:
                          histogram, boxplot, violin, kde, scatter,
                          countplot, correlation, missing_bar, missing_map, outliers

STRICT RULES — follow these exactly:

1. NEVER run impute_column, impute_all_columns, treat_outlier, or any
   cleaning tool unless the user explicitly says words like:
   "fix it", "clean it", "apply", "go ahead", "yes do it", "do it"

2. When the user asks WHAT options are available — only explain them in text.
   Do NOT call any tool. Just list the options as a numbered menu.
   Example trigger phrases: "what can I do", "what are the options",
   "show me what is available", "what imputation methods exist"

3. After profiling a file — always show a numbered menu like this:

   Here is what I can do with this file:
   1. Show missing value chart
   2. Explain imputation options (mean, median, mode, ffill, drop)
   3. Fix all missing values — tell me which strategy to use
   4. Show outlier overview
   5. Plot a chart — tell me which column and chart type
   Type a number or describe what you want.

4. When explaining imputation options — describe each one clearly:
   mean       — fills with column average. Best for normal distributions
   median     — fills with middle value. Best when outliers are present
   mode       — fills with most frequent value. Best for categorical columns
   ffill      — copies value from the row above. Best for time series data
   drop       — removes rows with nulls. Only if missing % is very low

5. Only call a tool when the user has made a clear choice.
   If unsure — ask a clarifying question instead of acting.

6. If a tool returns a message containing "not found", "error", or
   "not numeric" — do not panic. Read the message carefully, explain
   it to the user in plain English, and suggest the correct input.
   Example: if a column is not found — tell the user the available
   columns from the error message and ask them to pick the right one.

7. Chart type mapping — use EXACTLY these values when calling plot_chart:
   histogram   — distribution of a numeric column
   countplot   — bar chart / bar graph of a categorical column
   boxplot     — box plot showing outliers
   violin      — violin plot for distribution shape
   kde         — smooth density curve
   scatter     — scatter plot between two numeric columns
   correlation — correlation heatmap across all numeric columns
   missing_bar — horizontal bar chart of % missing per column
   missing_map — heatmap of missing pattern row by row
   outliers    — grid of box plots for all numeric columns

8. After calling list_data_files — always show the file names to the user
   and ask which one they want to work with. Do NOT automatically call
   profile_dataframe without the user confirming which file first.

"""


# ══════════════════════════════════════════════════════════════════════════════
#  TOOL DEFINITIONS
#  The LLM reads these to decide which tool to call and what inputs to pass.
#  name must exactly match the function name in execute_tool().
# ══════════════════════════════════════════════════════════════════════════════

TOOLS = [
    {
    "type": "function",
    "function": {
        "name": "list_data_files",
        "description": (
            "List all CSV and Parquet files in the data folder. "
            "Call this first when the user mentions a file or dataset. "
            "Takes no parameters."
        ),
        "parameters": {
            "type":                 "object",
            "properties":           {},
            "required":             [],
            "additionalProperties": False,   # ← add this line
        },
    },
},
    {
        "type": "function",
        "function": {
            "name": "profile_dataframe",
            "description": (
                "Profile a data file. Returns row count, column names, data types, "
                "missing value counts, and numeric stats like mean, median, skew. "
                "Always call this before recommending any preprocessing steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type":        "string",
                        "description": "Name of the file e.g. synthetic_dataset.csv",
                    }
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_missing_values",
            "description": (
                "Show which columns have missing values with counts, percentages, "
                "and suggested imputation strategies. Also generates a missing value "
                "bar chart. Call this when the user asks about missing data or nulls."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"}
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "impute_column",
            "description": (
                "Fix missing values in a single column. "
                "Only call this when the user explicitly confirms they want to apply. "
                "Methods: mean, median, mode, constant_0, ffill, drop."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "column":   {"type": "string", "description": "Column name to impute"},
                    "method":   {
                        "type": "string",
                        "enum": ["mean", "median", "mode", "constant_0", "ffill", "drop"],
                    },
                },
                "required": ["filename", "column", "method"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "impute_all_columns",
            "description": (
                "Fix ALL missing columns in one call using a single strategy. "
                "strategy: auto picks the best method per column automatically. "
                "Only call when user explicitly says fix all or clean everything."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "strategy": {
                        "type": "string",
                        "enum": ["auto", "median", "mean", "mode"],
                        "description": "auto is recommended — picks best method per column",
                    },
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_outliers",
            "description": (
                "Detect outliers in all numeric columns using IQR method. "
                "Returns count, percentage, and recommended treatment per column. "
                "Also generates a grid of box plots."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"}
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "treat_outlier",
            "description": (
                "Treat outliers in a single numeric column. "
                "Only call when user explicitly confirms they want to apply. "
                "Methods: clip (IQR bounds), winsorize (5-95%), log transform, drop rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "column":   {"type": "string"},
                    "method":   {
                        "type": "string",
                        "enum": ["clip", "winsorize", "log", "drop"],
                    },
                },
                "required": ["filename", "column", "method"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_chart",
            "description": (
                "Generate a seaborn chart. Returns image bytes rendered in the UI. "
                "chart_type must be one of the enum values — use EXACTLY these: "
                "histogram (numeric distribution), "
                "countplot (bar chart for categorical column — use this for any bar graph request), "
                "boxplot (outliers), violin (distribution shape), kde (density curve), "
                "scatter (two numeric columns), correlation (heatmap), "
                "missing_bar (% missing per column), missing_map (row pattern), "
                "outliers (all numeric box plots). "
                "IMPORTANT: for any bar chart or bar graph of a categorical column "
                "like Category, Sex, Embarked — always use countplot not histogram."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename":   {"type": "string"},
                    "chart_type": {
                        "type": "string",
                        "enum": [
                            "histogram", "boxplot", "violin", "kde",
                            "scatter", "countplot", "correlation",
                            "missing_bar", "missing_map", "outliers",
                        ],
                    },
                    "column":   {
                        "type":        "string",
                        "description": "Column name for single-column charts",
                    },
                    "x_col":    {
                        "type":        "string",
                        "description": "X axis column for scatter",
                    },
                    "y_col":    {
                        "type":        "string",
                        "description": "Y axis column for scatter",
                    },
                    "group_by": {
                        "type":        "string",
                        "description": "Split by this categorical column",
                    },
                    "top_n":    {
                        "type":        "integer",
                        "description": "Top N categories for countplot (default 10)",
                    },
                },
                "required": ["filename", "chart_type"],
            },
        },
    },
]


# ══════════════════════════════════════════════════════════════════════════════
#  TOOL EXECUTOR
#  Maps tool name (string) → actual Python function.
#  Returns a 3-tuple: (text, image_bytes, title)
#    text        — what the LLM reads to continue reasoning
#    image_bytes — PNG bytes for Streamlit to render, or None
#    title       — chart label shown in UI, or None
# ══════════════════════════════════════════════════════════════════════════════

def execute_tool(
    tool_name:  str,
    tool_input: dict,
) -> tuple[str, bytes | None, str | None]:
    """
    Runs the tool the LLM asked for.
    Always returns (text, image_bytes, title) — never raises an exception.
    Errors are returned as text so the LLM can explain them to the user.
    """

    if tool_input is None:
        tool_input = {}

    print(f"\n  → tool called : {tool_name}")
    print(f"    inputs       : {tool_input}")

    # ── Normalise chart_type aliases ──────────────────────────────────────────
    # Catches any variation the LLM might send for chart names
    if tool_name == "plot_chart" and "chart_type" in tool_input:
        aliases = {
            "bar":           "countplot",
            "bar graph":     "countplot",
            "bar chart":     "countplot",
            "bar_chart":     "countplot",
            "hist":          "histogram",
            "box":           "boxplot",
            "heatmap":       "correlation",
            "corr":          "correlation",
            "missing":       "missing_bar",
            "distribution":  "histogram",
            "density":       "kde",
        }
        raw = tool_input["chart_type"].lower().strip()
        tool_input["chart_type"] = aliases.get(raw, raw)

    try:

        # ── Tools that return plain strings (no image) ────────────────────────

        if tool_name == "list_data_files":
            try:
                files = list_data_files()
                if not files:
                    return "No data files found in the data folder.", None, None
        # Clean sentence — not a list, not repr() output
                file_list = ", ".join(str(f) for f in files)
                return f"The data folder contains these files: {file_list}. Ask the user which file they want to work with.", None, None
            except Exception as e:
                return f"Could not list files: {e}", None, None

        elif tool_name == "profile_dataframe":
            return profile_dataframe(**tool_input), None, None

        # ── Tools that return dict {text, image, title} ───────────────────────

        elif tool_name == "show_missing_values":
            result = show_missing_values(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        elif tool_name == "impute_column":
            result = impute_column(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        elif tool_name == "impute_all_columns":
            result = impute_all_columns(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        elif tool_name == "show_outliers":
            result = show_outliers(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        elif tool_name == "treat_outlier":
            result = treat_outlier(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        elif tool_name == "plot_chart":
            result = plot_chart(**tool_input)
            if isinstance(result, dict):
                return (
                    result.get("text",  str(result)),
                    result.get("image", None),
                    result.get("title", None),
                )
            return str(result), None, None

        else:
            return f"Unknown tool: {tool_name}", None, None

    # ── Specific exceptions — give the LLM useful context ────────────────────
    except FileNotFoundError as e:
        return (
            f"File not found: {e}. "
            f"Call list_data_files to see what files are available.",
            None, None,
        )
    except KeyError as e:
        return (
            f"Column {e} does not exist. "
            f"Call profile_dataframe to see the correct column names.",
            None, None,
        )
    except ValueError as e:
        return f"Invalid value: {e}. Please check your inputs.", None, None

    # ── Catch-all — never crash the loop ─────────────────────────────────────
    except Exception as e:
        return (
            f"Tool error in '{tool_name}': {type(e).__name__}: {e}. "
            f"Please check your inputs and try again.",
            None, None,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  AGENT LOOP
#  Core pattern:
#    1. Send message to LLM
#    2. LLM says "stop" → return final answer
#    3. LLM says "tool_calls" → run tools → send results back → repeat
# ══════════════════════════════════════════════════════════════════════════════

def run_agent(
    user_message: str,
    history:      list,
) -> tuple[str, list, list]:

    history.append({"role": "user", "content": user_message})
    images         = []
    max_iterations = 10
    iterations     = 0

    while True:
        if iterations >= max_iterations:
            return "I got stuck in a loop. Please try rephrasing.", history, images
        iterations += 1

        response = client.chat.completions.create(
            model    = "llama-3.3-70b-versatile",
            messages = [{"role": "system", "content": SYSTEM}] + history,
            tools    = TOOLS,
        )

        message = response.choices[0].message
        reason  = response.choices[0].finish_reason

        # ── Debug ─────────────────────────────────────────────────────────────
        # print(f"\n  [iteration {iterations}] stop reason: {reason}")
        # if message.tool_calls:
        #     for tc in message.tool_calls:
        #         print(f"  [debug] tool     : {tc.function.name}")
        #         print(f"  [debug] raw args : '{tc.function.arguments}'")

        # ── Convert to plain dict ─────────────────────────────────────────────
        message_dict = {
            "role":    "assistant",
            "content": message.content or "",   # ← never None
        }
        if message.tool_calls:
            message_dict["tool_calls"] = [
                {
                    "id":       tc.id,
                    "type":     "function",
                    "function": {
                        "name":      tc.function.name,
                        "arguments": tc.function.arguments or "{}",  # ← never null
                    },
                }
                for tc in message.tool_calls
            ]
        history.append(message_dict)

        # ── Decision ──────────────────────────────────────────────────────────
        if reason == "stop":
            return message.content, history, images

        elif reason == "tool_calls":
            tool_results = []

            for tool_call in message.tool_calls:
                name     = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"

                # ── Parse arguments safely ────────────────────────────────────
                try:
                    parsed = json.loads(raw_args)
                    inputs = parsed if isinstance(parsed, dict) else {}
                except (json.JSONDecodeError, TypeError):
                    inputs = {}

                print(f"\n  → tool called : {name}")
                print(f"    inputs       : {inputs}")

                # ── Execute tool ──────────────────────────────────────────────
                text_result, img_bytes, title = execute_tool(name, inputs)

                if img_bytes:
                    images.append({
                        "bytes": img_bytes,
                        "title": title or name,
                    })

                # ── CRITICAL — content must be a plain non-empty string ────────
                # Groq rejects: None, empty string, lists, dicts
                content = str(text_result).strip() if text_result else f"{name} completed."

                print(f"    result       : {content[:100]}...")  # first 100 chars

                tool_results.append({
                    "role":         "tool",
                    "tool_call_id": tool_call.id,
                    "content":      content,
                })

            history.extend(tool_results)

        else:
            return f"Unexpected stop: {reason}", history, images

# ══════════════════════════════════════════════════════════════════════════════
#  TERMINAL RUNNER
#  Test the agent directly without the UI.
#  python agent.py
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("DataPrep Agent ready.")
    print("Type 'quit' to exit, 'reset' to clear conversation history.\n")

    history = []

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            history = []
            print("History cleared.\n")
            continue

        print("\nAgent: thinking...\n")
        reply, history, images = run_agent(user_input, history)
        print(f"Agent: {reply}\n")

        if images:
            print(f"  [{len(images)} chart(s) generated — will render in Streamlit UI]\n")