# tools/visualization_tools.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent)) 

from server import mcp
from utils.file_reader import get_dataframe
from utils.plot_helpers import (
    histogram, boxplot, violin_plot, kde_plot,
    scatter_plot, countplot, correlation_heatmap,
    missing_bar, missing_heatmap, outlier_overview,
)
import pandas as pd

# ── Chart registry ─────────────────────────────────────────────────────────────
# Maps chart_type string → which columns it needs
# The agent reads this to know what to pass in
CHART_REGISTRY = {
    "histogram":   "one numeric column",
    "boxplot":     "one numeric column, optional group_by",
    "violin":      "one numeric column, optional group_by",
    "kde":         "one numeric column, optional group_by",
    "scatter":     "x_col and y_col (both numeric), optional hue_col",
    "countplot":   "one categorical column",
    "correlation": "no column needed — uses all numeric columns",
    "missing_bar": "no column needed — shows all columns",
    "missing_map": "no column needed — shows row pattern",
    "outliers":    "no column needed — all numeric columns",
}

@mcp.tool()
def plot_chart(
    filename:  str,
    chart_type: str,
    column:    str = None,
    x_col:     str = None,
    y_col:     str = None,
    group_by:  str = None,
    hue_col:   str = None,
    top_n:     int = 10,
) -> str:

    df = get_dataframe(filename)

    # ── Route to the right helper ──────────────────────────────────────────────
    if column and column not in df.columns:
        return {
            "text":  f"Column '{column}' not found. Available: {', '.join(df.columns)}",
            "image": None,
            "title": None,
        }

    img_bytes = None
    title     = chart_type

    if chart_type == "histogram":
        img_bytes = histogram(df, column)
        title     = f"Histogram — {column}"
    elif chart_type == "boxplot":
        img_bytes = boxplot(df, column, group_by)
        title     = f"Box plot — {column}"
    elif chart_type == "violin":
        img_bytes = violin_plot(df, column, group_by)
        title     = f"Violin — {column}"
    elif chart_type == "kde":
        img_bytes = kde_plot(df, column, group_by)
        title     = f"KDE — {column}"
    elif chart_type == "scatter":
        if not x_col or not y_col:
            return {"text": "scatter needs x_col and y_col.", "image": None, "title": None}
        img_bytes = scatter_plot(df, x_col, y_col)
        title     = f"Scatter — {x_col} vs {y_col}"
    elif chart_type == "countplot":
        img_bytes = countplot(df, column, top_n)
        title     = f"Count — {column}"
    elif chart_type == "correlation":
        img_bytes = correlation_heatmap(df)
        title     = "Correlation matrix"
    elif chart_type == "missing_bar":
        img_bytes = missing_bar(df)
        title     = "Missing values"
    elif chart_type == "missing_map":
        img_bytes = missing_heatmap(df)
        title     = "Missing value map"
    elif chart_type == "outliers":
        img_bytes = outlier_overview(df)
        title     = "Outlier overview"
    else:
        return {"text": f"Unknown chart_type '{chart_type}'.", "image": None, "title": None}

    return {
        "text":  f"Here is the {title} chart.",
        "image": img_bytes,   # bytes — Streamlit renders directly
        "title": title,
    }