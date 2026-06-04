import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io

PLOTS_DIR = Path(__file__).parent.parent / "outputs" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── One save helper — everything calls this ───────────────────────────────────
def _to_bytes(fig) -> bytes:
    """
    Convert a matplotlib figure to PNG bytes in memory.
    No file saved — bytes go straight to Streamlit.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# ─────────────────────────────────────────────────────────────────────────────
#  DISTRIBUTION CHARTS  (seaborn figure-level functions)
# ─────────────────────────────────────────────────────────────────────────────

def histogram(df: pd.DataFrame, column: str) -> str:
    """
    sns.displot — figure-level histogram + KDE.
    Seaborn creates and manages the figure itself (returns a FacetGrid).
    We just annotate it and save.
    """
    s   = df[column].dropna()
    fig = sns.displot(s, kde=True, color="#7c6ddb",
                      height=4, aspect=2).figure
    ax  = fig.axes[0]
    ax.axvline(s.mean(),   color="#e05c5c", linewidth=1.8,
               linestyle="--", label=f"Mean {s.mean():.2f}")
    ax.axvline(s.median(), color="#34a88c", linewidth=1.8,
               linestyle=":",  label=f"Median {s.median():.2f}")
    ax.set_title(f"Distribution — {column}  (skew: {s.skew():.2f})")
    ax.legend(fontsize=9)
    return _to_bytes(fig)  


def boxplot(df: pd.DataFrame, column: str, group_by: str = None) -> str:
    """
    sns.catplot with kind='box' — figure-level box plot.
    group_by splits into one box per category along x.
    """
    fig = sns.catplot(
        data=df, y=column, x=group_by,       # x=None is fine — single box
        kind="box", palette="muted",
        height=4, aspect=2,
        order=df[group_by].value_counts().index[:10].tolist() if group_by else None
    ).figure
    fig.axes[0].set_title(
        f"{column} by {group_by}" if group_by else f"Box plot — {column}"
    )
    return _to_bytes(fig)  


def violin_plot(df: pd.DataFrame, column: str, group_by: str = None) -> str:
    """
    sns.catplot with kind='violin' — figure-level violin.
    inner='box' draws the mini box plot inside the violin.
    """
    fig = sns.catplot(
        data=df, y=column, x=group_by,
        kind="violin", palette="muted",
        inner="box", height=4, aspect=2,
        order=df[group_by].value_counts().index[:6].tolist() if group_by else None
    ).figure
    fig.axes[0].set_title(
        f"{column} by {group_by}" if group_by else f"Violin — {column}"
    )
    return _to_bytes(fig)  


def kde_plot(df: pd.DataFrame, column: str, group_by: str = None) -> str:
    """
    sns.displot with kind='kde'.
    With group_by: overlapping filled curves per category — great for comparison.
    hue= is the seaborn way to split by a column.
    """
    fig = sns.displot(
        data=df, x=column, hue=group_by,
        kind="kde", fill=True, alpha=0.4,
        palette="muted", height=4, aspect=2
    ).figure
    fig.axes[0].set_title(
        f"KDE — {column} by {group_by}" if group_by else f"KDE — {column}"
    )
    return _to_bytes(fig)  


def countplot(df: pd.DataFrame, column: str, top_n: int = 10) -> str:
    """
    sns.catplot with kind='count' — figure-level bar chart of value counts.
    order= ensures we show the top N most frequent values.
    """
    order = df[column].value_counts().index[:top_n].tolist()
    fig   = sns.catplot(
        data=df, x=column, kind="count",
        order=order, palette="muted",
        height=4, aspect=2
    ).figure
    ax = fig.axes[0]
    ax.set_title(f"Value counts — {column}  (top {top_n})")
    ax.tick_params(axis="x", rotation=30)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=8)
    return _to_bytes(fig)  


def scatter_plot(df: pd.DataFrame, x_col: str, y_col: str,
                 hue_col: str = None) -> str:
    """
    sns.relplot with kind='scatter' — figure-level scatter.
    Without hue: adds a regression line via a second lmplot layer.
    """
    fig = sns.relplot(
        data=df, x=x_col, y=y_col, hue=hue_col,
        kind="scatter", palette="muted",
        alpha=0.6, height=4, aspect=1.6
    ).figure
    fig.axes[0].set_title(f"{x_col} vs {y_col}")
    return _to_bytes(fig)  


# ─────────────────────────────────────────────────────────────────────────────
#  MULTI-COLUMN CHARTS  (these need axes-level since they span many columns)
# ─────────────────────────────────────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame) -> str:
    """
    sns.heatmap — axes-level, but we create the figure cleanly ourselves.
    Masks the upper triangle so it's not duplicated.
    """
    num_df = df.select_dtypes(include=np.number)
    corr   = num_df.corr()
    mask   = np.triu(np.ones_like(corr, dtype=bool), k=1)
    size   = max(6, len(corr) * 0.9)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, mask=mask, ax=ax)
    ax.set_title("Correlation matrix")
    return _to_bytes(fig)  


def missing_bar(df: pd.DataFrame) -> str:
    """
    Horizontal bar chart of % missing per column.
    Colours: red > 40%, orange > 10%, purple otherwise.
    """
    miss = (df.isnull().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]

    if miss.empty:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.axis("off")
        return _save(fig, "missing_bar.png")

    colors = ["#e05c5c" if v > 40 else "#f0a04b" if v > 10 else "#7c6ddb"
              for v in miss.values]
    fig, ax = plt.subplots(figsize=(8, max(3, len(miss) * 0.5)))
    sns.barplot(x=miss.values, y=miss.index, palette=colors,
                orient="h", ax=ax)
    ax.set_xlabel("% Missing")
    ax.set_title("Missing values by column")
    for i, v in enumerate(miss.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    return _to_bytes(fig)  


def missing_heatmap(df: pd.DataFrame) -> str:
    """
    sns.heatmap of the boolean null mask.
    White = present, purple = missing.
    Reveals row-level patterns — e.g. rows missing multiple columns together.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df.isnull().T, cbar=False,
                cmap=["#f0f0f0", "#7c6ddb"],
                yticklabels=True, xticklabels=False, ax=ax)
    ax.set_title("Missing value map  (purple = missing)")
    ax.set_xlabel("Rows")
    return _to_bytes(fig)  


def outlier_overview(df: pd.DataFrame) -> str:
    """
    Grid of sns box plots — one per numeric column.
    Uses seaborn axes-level boxplot in a matplotlib subplot grid.
    """
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    n        = len(num_cols)
    ncols    = min(3, n)
    nrows    = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(5 * ncols, 4 * nrows),
                             squeeze=False)
    for i, col in enumerate(num_cols):
        ax = axes[i // ncols][i % ncols]
        sns.boxplot(data=df, y=col, ax=ax, color="#7c6ddb",
                    flierprops=dict(marker="o", color="#e05c5c",
                                   markersize=4, alpha=0.6))
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("")
    for j in range(i + 1, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("Outlier overview — all numeric columns", y=1.01)
    fig.tight_layout()
    return _to_bytes(fig)  


def before_after_plot(df_before: pd.DataFrame, df_after: pd.DataFrame,
                      column: str, treatment: str) -> str:
    """
    Side-by-side sns.histplot — before vs after a transformation.
    Shared by both imputation and outlier tools.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, data, label, color in zip(
        axes,
        [df_before, df_after],
        ["Before", f"After — {treatment}"],
        ["#a78bfa", "#34a88c"]
    ):
        s = data[column].dropna()
        sns.histplot(s, kde=True, ax=ax, color=color, edgecolor="white")
        ax.axvline(s.mean(), color="#e05c5c", linewidth=1.5,
                   linestyle="--", label=f"Mean {s.mean():.2f}")
        ax.set_title(f"{label}\nskew: {s.skew():.2f}")
        ax.legend(fontsize=8)
    fig.suptitle(f"{column} — before vs after {treatment}")
    fig.tight_layout()
    return _to_bytes(fig)  


