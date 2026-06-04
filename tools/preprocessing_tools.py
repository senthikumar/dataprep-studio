import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from server import mcp
from utils.file_reader import get_dataframe, save_dataframe
from utils.plot_helpers import before_after_plot, missing_bar, missing_heatmap, outlier_overview
import pandas as pd
import numpy as np

DATA_DIR    = Path(__file__).parent.parent / "data"
OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"

# ─────────────────────────────────────────────────────────────────────────────
#  LIST FILES
# ─────────────────────────────────────────────────────────────────────────────

@mcp.tool()
def list_data_files() -> list:
    """Return all CSV and Parquet filenames in the data/ folder."""
    return [
        f.name for f in DATA_DIR.iterdir()
        if f.suffix in (".csv", ".parquet")
    ]


# ─────────────────────────────────────────────────────────────────────────────
#  PROFILE
# ─────────────────────────────────────────────────────────────────────────────

@mcp.tool()
def profile_dataframe(filename: str) -> str:
    """
    Profile a data file and return a full summary.
    Returns row count, column names, dtypes, missing value
    counts and percentages, and numeric stats (mean, median,
    std, min, max, skew) for each column.
    No image generated — text only.
    """
    df      = get_dataframe(filename)
    profile = {
        "rows":           len(df),
        "columns":        len(df.columns),
        "column_details": {}
    }

    for col in df.columns:
        s    = df[col]
        info = {
            "dtype":         str(s.dtype),
            "missing_count": int(s.isnull().sum()),
            "missing_pct":   round(s.isnull().mean() * 100, 2),
            "unique_values": int(s.nunique()),
        }
        if pd.api.types.is_numeric_dtype(s):
            clean = s.dropna()
            info.update({
                "mean":   round(clean.mean(), 3),
                "median": round(clean.median(), 3),
                "std":    round(clean.std(), 3),
                "min":    round(clean.min(), 3),
                "max":    round(clean.max(), 3),
                "skew":   round(clean.skew(), 3),
            })
        profile["column_details"][col] = info

    return str(profile)


# ─────────────────────────────────────────────────────────────────────────────
#  MISSING VALUE TOOLS
# ─────────────────────────────────────────────────────────────────────────────

@mcp.tool()
def show_missing_values(filename: str) -> dict:
    """
    Show which columns have missing values, how many, and what % they are.
    Returns a dict with:
      text  — summary of missing values with suggestions
      image — bytes of the missing bar chart (renders in Streamlit)
      title — chart title
    Call this before deciding on any imputation strategy.
    """
    df   = get_dataframe(filename)
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)

    if miss.empty:
        return {
            "text":  "No missing values found in this file.",
            "image": None,
            "title": None,
        }

    # ── Build text summary ────────────────────────────────────────────────────
    lines = [f"Missing values in '{filename}':\n"]
    for col, count in miss.items():
        pct   = round(count / len(df) * 100, 1)
        dtype = str(df[col].dtype)
        if pd.api.types.is_numeric_dtype(df[col]):
            skew       = df[col].skew()
            suggestion = "median (skewed)" if abs(skew) > 1 else "mean"
        else:
            suggestion = "mode"
        if pct > 40:
            suggestion = "consider dropping column"
        lines.append(
            f"  {col}: {count} missing ({pct}%)  "
            f"dtype={dtype}  → suggested: {suggestion}"
        )

    # ── Generate chart as bytes — no file saved ───────────────────────────────
    img_bytes = missing_bar(df)   # returns bytes from updated plot_helpers

    return {
        "text":  "\n".join(lines),
        "image": img_bytes,
        "title": "Missing values by column",
    }


@mcp.tool()
def impute_column(filename: str, column: str, method: str) -> dict:
    """
    Impute (fill) missing values in a single column.

    method options:
      mean       — fill with column average (use for normal distributions)
      median     — fill with middle value (use for skewed or with outliers)
      mode       — fill with most frequent value (use for categorical)
      constant_0 — fill with 0
      ffill      — forward fill (use for time-ordered data)
      drop       — drop rows where this column is null

    Returns a dict with:
      text  — summary of what changed
      image — before/after histogram as bytes (numeric columns only)
      title — chart title
    Saves the cleaned file as 'cleaned_<filename>'.
    """
    df_before = get_dataframe(filename)
    df_after  = df_before.copy()

    # ── Validate column ───────────────────────────────────────────────────────
    if column not in df_after.columns:
        return {
            "text":  f"Column '{column}' not found. Available: {list(df_after.columns)}",
            "image": None,
            "title": None,
        }

    before_null = df_after[column].isnull().sum()
    if before_null == 0:
        return {
            "text":  f"Column '{column}' has no missing values — nothing to impute.",
            "image": None,
            "title": None,
        }

    # ── Validate method ───────────────────────────────────────────────────────
    valid_methods = ["mean", "median", "mode", "constant_0", "ffill", "drop"]
    if method not in valid_methods:
        return {
            "text":  f"Unknown method '{method}'. Choose: {', '.join(valid_methods)}",
            "image": None,
            "title": None,
        }

    # ── Apply the chosen strategy ─────────────────────────────────────────────
    if method == "mean":
        fill_val = df_after[column].mean()
        df_after[column] = df_after[column].fillna(fill_val)
        detail = f"filled with mean ({fill_val:.3f})"

    elif method == "median":
        fill_val = df_after[column].median()
        df_after[column] = df_after[column].fillna(fill_val)
        detail = f"filled with median ({fill_val:.3f})"

    elif method == "mode":
        fill_val = df_after[column].mode()[0]
        df_after[column] = df_after[column].fillna(fill_val)
        detail = f"filled with mode ({fill_val})"

    elif method == "constant_0":
        df_after[column] = df_after[column].fillna(0)
        detail = "filled with 0"

    elif method == "ffill":
        df_after[column] = df_after[column].ffill()
        detail = "forward filled"

    elif method == "drop":
        rows_before  = len(df_after)
        df_after     = df_after.dropna(subset=[column]).reset_index(drop=True)
        rows_dropped = rows_before - len(df_after)
        detail       = f"dropped {rows_dropped} rows"

    after_null = df_after[column].isnull().sum()

    # ── Generate before/after chart as bytes (numeric only) ──────────────────
    img_bytes = None
    if pd.api.types.is_numeric_dtype(df_before[column]):
        img_bytes = before_after_plot(df_before, df_after, column, method)

    # ── Save cleaned file ─────────────────────────────────────────────────────
    saved_path = save_dataframe(df_after, f"cleaned_{filename}")

    return {
        "text": (
            f"Imputed '{column}' using {method}:\n"
            f"  Missing before : {before_null}\n"
            f"  Missing after  : {after_null}\n"
            f"  Action         : {detail}\n"
            f"  Cleaned file   : {saved_path}"
        ),
        "image": img_bytes,
        "title": f"Before / After — {column} ({method})",
    }


@mcp.tool()
def impute_all_columns(filename: str, strategy: str = "auto") -> dict:
    """
    Impute ALL columns with missing values in one call.

    strategy options:
      auto   — median for skewed numeric, mean for normal numeric, mode for categorical
      median — median for all numeric, mode for all categorical
      mean   — mean for all numeric, mode for all categorical
      mode   — mode for everything

    Returns a dict with:
      text  — column-by-column summary
      image — None (no chart for bulk imputation)
      title — None
    Saves cleaned file as 'cleaned_<filename>'.
    """
    df        = get_dataframe(filename)
    miss_cols = [c for c in df.columns if df[c].isnull().sum() > 0]

    if not miss_cols:
        return {
            "text":  "No missing values found — nothing to impute.",
            "image": None,
            "title": None,
        }

    lines = [f"Imputing all missing columns in '{filename}' (strategy: {strategy}):\n"]

    for col in miss_cols:
        before_null = df[col].isnull().sum()
        is_num      = pd.api.types.is_numeric_dtype(df[col])

        # ── Pick method ───────────────────────────────────────────────────────
        if strategy == "auto":
            method = ("median" if abs(df[col].skew()) > 1 else "mean") if is_num else "mode"
        elif strategy in ("mean", "median"):
            method = strategy if is_num else "mode"
        else:
            method = "mode"

        # ── Apply ─────────────────────────────────────────────────────────────
        if method == "mean":
            fill_val = df[col].mean()
        elif method == "median":
            fill_val = df[col].median()
        else:
            fill_val = df[col].mode()[0]

        df[col] = df[col].fillna(fill_val)
        lines.append(f"  {col}: {before_null} nulls → {method} (filled with {fill_val})")

    saved_path = save_dataframe(df, f"cleaned_{filename}")
    lines.append(f"\nCleaned file saved: {saved_path}")

    return {
        "text":  "\n".join(lines),
        "image": None,    # bulk operation — no single chart
        "title": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  OUTLIER TOOLS
# ─────────────────────────────────────────────────────────────────────────────

def _iqr_bounds(series: pd.Series):
    """Return (lower, upper) IQR fence. Internal helper — not a tool."""
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR    = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR


@mcp.tool()
def show_outliers(filename: str) -> dict:
    """
    Detect outliers in all numeric columns using the IQR method.
    Returns a dict with:
      text  — count and % of outliers per column with recommended treatment
      image — grid of box plots as bytes
      title — chart title
    """
    df       = get_dataframe(filename)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    if not num_cols:
        return {
            "text":  "No numeric columns found.",
            "image": None,
            "title": None,
        }

    lines = [f"Outlier analysis for '{filename}' (IQR method):\n"]

    for col in num_cols:
        s       = df[col].dropna()
        lo, hi  = _iqr_bounds(s)
        n_out   = int(((s < lo) | (s > hi)).sum())
        pct_out = round(n_out / len(s) * 100, 1)
        skew    = round(s.skew(), 2)

        if n_out == 0:
            suggestion = "none needed"
        elif pct_out > 10:
            suggestion = "winsorize (high outlier rate)"
        elif s.min() > 0 and skew > 1:
            suggestion = "log transform (right-skewed positive values)"
        else:
            suggestion = "clip to IQR bounds"

        lines.append(
            f"  {col}: {n_out} outliers ({pct_out}%)  "
            f"range=[{s.min():.2f}, {s.max():.2f}]  skew={skew}  → {suggestion}"
        )

    # ── Generate overview chart as bytes ──────────────────────────────────────
    img_bytes = outlier_overview(df)   # returns bytes from updated plot_helpers

    return {
        "text":  "\n".join(lines),
        "image": img_bytes,
        "title": "Outlier overview — all numeric columns",
    }


@mcp.tool()
def treat_outlier(filename: str, column: str, method: str) -> dict:
    """
    Treat outliers in a single numeric column.

    method options:
      clip      — cap values at IQR lower/upper fence (safest default)
      winsorize — cap at 5th and 95th percentile (softer than clip)
      log       — log(1+x) transform (only works if all values > 0)
      drop      — remove rows containing outliers (reduces dataset size)

    Returns a dict with:
      text  — summary of what changed
      image — before/after histogram as bytes
      title — chart title
    Saves cleaned file as 'cleaned_<filename>'.
    """
    df_before = get_dataframe(filename)
    df_after  = df_before.copy()

    # ── Validate column ───────────────────────────────────────────────────────
    if column not in df_after.columns:
        available = ", ".join(df_after.columns.tolist())
        return {
            "text":  f"Column '{column}' not found. Available: {available}",
            "image": None,
            "title": None,
        }

    if not pd.api.types.is_numeric_dtype(df_after[column]):
        numeric = df_after.select_dtypes(include="number").columns.tolist()
        return {
            "text": (
                f"Column '{column}' is not numeric. "
                f"Outlier treatment only works on numeric columns. "
                f"Numeric columns: {', '.join(numeric)}"
            ),
            "image": None,
            "title": None,
        }

    s        = df_after[column].dropna()
    lo, hi   = _iqr_bounds(s)
    n_before = int(((s < lo) | (s > hi)).sum())

    if n_before == 0:
        return {
            "text":  f"No outliers found in '{column}' using IQR method.",
            "image": None,
            "title": None,
        }

    # ── Apply treatment ───────────────────────────────────────────────────────
    if method == "clip":
        df_after[column] = df_after[column].clip(lo, hi)
        detail = f"clipped to [{lo:.3f}, {hi:.3f}]"

    elif method == "winsorize":
        p5, p95 = df_after[column].quantile(0.05), df_after[column].quantile(0.95)
        df_after[column] = df_after[column].clip(p5, p95)
        detail = f"winsorized to [{p5:.3f}, {p95:.3f}]"

    elif method == "log":
        if df_after[column].min() <= 0:
            return {
                "text":  f"Cannot log transform '{column}' — contains zero or negative values.",
                "image": None,
                "title": None,
            }
        df_after[column] = np.log1p(df_after[column])
        detail = "log(1+x) applied"

    elif method == "drop":
        mask         = (df_after[column] >= lo) & (df_after[column] <= hi)
        rows_dropped = (~mask).sum()
        df_after     = df_after[mask].reset_index(drop=True)
        detail       = f"dropped {rows_dropped} rows"

    else:
        return {
            "text":  f"Unknown method '{method}'. Choose: clip, winsorize, log, drop",
            "image": None,
            "title": None,
        }

    # ── After outlier count ───────────────────────────────────────────────────
    s_after  = df_after[column].dropna()
    lo2, hi2 = _iqr_bounds(s_after)
    n_after  = int(((s_after < lo2) | (s_after > hi2)).sum())

    # ── Generate before/after chart as bytes ──────────────────────────────────
    img_bytes = before_after_plot(df_before, df_after, column, method)

    # ── Save cleaned file ─────────────────────────────────────────────────────
    out_file = save_dataframe(df_after, f"cleaned_{filename}")

    return {
        "text": (
            f"Outlier treatment for '{column}' using {method}:\n"
            f"  Outliers before : {n_before}\n"
            f"  Outliers after  : {n_after}\n"
            f"  Action          : {detail}\n"
            f"  Skew before     : {df_before[column].skew():.3f}\n"
            f"  Skew after      : {df_after[column].skew():.3f}\n"
            f"  Cleaned file    : {out_file}"
        ),
        "image": img_bytes,
        "title": f"Before / After — {column} ({method})",
    }