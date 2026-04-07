"""
historical_sentiment_analysis.py
=================================
Full sentiment analysis pipeline for early American newspaper data.
Produces per-figure time-series charts, a comparison chart, an annual
heatmap, a CSV, and a JSON file for the interactive web app.

All shared configuration (figures, aliases, events, lexicon) lives in
config.py -- edit that file to add figures, nicknames, or events.

Run:
    python historical_sentiment_analysis.py
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import spacy
from scipy.signal import savgol_filter

from config import (
    FIGURES,
    EVENTS,
    build_mention_regex,
    build_analyzer,
    score_article,
    aggregate,
    assemble_json,
    write_json,
)
from ocr_cleaner import clean_dataframe_column

warnings.filterwarnings("ignore")

nlp = spacy.load("en_core_web_sm")

# -- Plotting constants --------------------------------------------------------

FIGURE_COLORS = [
    "#2471a3", "#e07b39", "#27ae60", "#8e44ad",
    "#c0392b", "#1a5276", "#b7950b", "#117a65",
]

# -- Data loading --------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    print(f"Loading {path}...")
    df = pd.read_parquet(path)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns")

    df["date"] = pd.to_datetime(df["date"], errors="coerce", infer_datetime_format=True)
    n_null = df["date"].isna().sum()
    if n_null:
        print(f"  (!)  {n_null:,} rows with unparseable dates -- dropped")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["raw_text"] = df["raw_text"].fillna("").astype(str)

    print(f"  Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df

# -- Entity detection ----------------------------------------------------------

def detect_mentions(df: pd.DataFrame, figures: list[str]) -> pd.DataFrame:
    """Add a boolean mentions_<figure> column for each figure."""
    print("Detecting figure mentions...")
    patterns = build_mention_regex(figures)
    texts = df["raw_text"].tolist()
    for fig, pat in patterns.items():
        col = f"mentions_{fig}"
        df[col] = [bool(pat.search(t)) for t in texts]
        print(f"  {fig}: {df[col].sum():,} articles")
    return df

# -- Sentiment scoring ---------------------------------------------------------

def compute_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    print("Scoring article sentiment...")
    analyzer = build_analyzer()
    df["sentiment"] = [score_article(t, analyzer) for t in df["raw_text"]]
    print(f"  Mean overall sentiment: {df['sentiment'].mean():.3f}")
    return df

# -- Smoothing -----------------------------------------------------------------

def smooth(series: pd.Series, window: int = 5) -> np.ndarray:
    """Savitzky-Golay smoothing; falls back to rolling mean for short series."""
    vals = series.values
    if len(vals) < window + 2:
        return vals
    try:
        wl = min(window, len(vals) - 1 if len(vals) % 2 == 0 else len(vals))
        return savgol_filter(vals, window_length=wl, polyorder=2)
    except Exception:
        return pd.Series(vals).rolling(3, min_periods=1, center=True).mean().values

# -- Plotting helpers ----------------------------------------------------------

def sentiment_color(val: float) -> str:
    if val >  0.05: return "#27ae60"
    if val < -0.05: return "#c0392b"
    return "#7f8c8d"

def add_event_lines(ax, events, date_range=None, label_offset=0.02, alpha=0.55):
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    for ev in events:
        d = pd.Timestamp(ev["date"])
        if date_range and not (date_range[0] <= d <= date_range[1]):
            continue
        ax.axvline(d, color=ev["color"], linewidth=0.9, linestyle="--", alpha=alpha)
        ax.text(d, ymax - label_offset * span, ev["label"],
                rotation=90, fontsize=5.5, color=ev["color"],
                va="top", ha="right", alpha=0.8)

# -- Per-figure chart ----------------------------------------------------------

def plot_figure_timeseries(
    df: pd.DataFrame,
    figure: str,
    freq: str,
    out_dir: Path,
    events: list[dict],
) -> None:
    agg = aggregate(df, figure, freq)
    if agg.empty or len(agg) < 3:
        print(f"  (!)  Not enough data for {figure} -- skipping plot")
        return

    fig = plt.figure(figsize=(15, 9), facecolor="#fafaf8")
    gs  = GridSpec(3, 1, height_ratios=[3, 1.2, 1], hspace=0.08)

    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#f5f5f0")
    dates         = agg.index.to_pydatetime()
    scores        = agg["mean_sentiment"].values
    smooth_scores = smooth(agg["mean_sentiment"])
    colors        = [sentiment_color(v) for v in scores]

    ax1.scatter(dates, scores, c=colors,
                s=agg["article_count"].clip(1, 40) * 3, alpha=0.55, zorder=3)
    ax1.plot(dates, smooth_scores, color="#2c3e50", linewidth=2.2,
             label="Smoothed trend", zorder=4)
    ax1.axhline(0, color="#95a5a6", linewidth=0.8)
    ax1.fill_between(dates, smooth_scores, 0,
                     where=(smooth_scores >= 0), alpha=0.12, color="#27ae60")
    ax1.fill_between(dates, smooth_scores, 0,
                     where=(smooth_scores <  0), alpha=0.12, color="#c0392b")
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Compound Sentiment\n(-1 hostile -> +1 laudatory)", fontsize=9)
    ax1.set_title(f"Newspaper Sentiment: {figure}",
                  fontsize=14, fontweight="bold", pad=10, color="#2c3e50")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1.grid(axis="y", alpha=0.3, linestyle=":")
    pos_patch = mpatches.Patch(color="#27ae60", alpha=0.6, label="Positive")
    neg_patch = mpatches.Patch(color="#c0392b", alpha=0.6, label="Negative")
    ax1.legend(handles=[pos_patch, neg_patch], loc="upper right", fontsize=8)
    add_event_lines(ax1, events, date_range=(dates.min(), dates.max()))

    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor("#f5f5f0")
    ax2.bar(dates, agg["article_count"].values, width=20,
            color=[sentiment_color(v) for v in scores], alpha=0.65, zorder=3)
    ax2.set_ylabel("Articles\nper Period", fontsize=8)
    ax2.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax2.grid(axis="y", alpha=0.3, linestyle=":")
    plt.setp(ax2.get_xticklabels(), visible=False)
    add_event_lines(ax2, events, date_range=(dates.min(), dates.max()), label_offset=0)

    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor("#f5f5f0")
    ax3.stackplot(dates,
                  agg["positive_pct"].fillna(0).values,
                  agg["neutral_pct"].fillna(0).values,
                  agg["negative_pct"].fillna(0).values,
                  colors=["#27ae60", "#95a5a6", "#c0392b"], alpha=0.7,
                  labels=["Positive %", "Neutral %", "Negative %"])
    ax3.set_ylabel("Tone Mix %", fontsize=8)
    ax3.set_ylim(0, 100)
    ax3.yaxis.set_major_locator(plt.FixedLocator([0, 50, 100]))
    ax3.legend(loc="upper right", fontsize=7, ncol=3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    add_event_lines(ax3, events, date_range=(dates.min(), dates.max()), label_offset=0)

    fig.text(0.5, 0.01,
             f"Source: Historical American newspapers  |  "
             f"Aggregation: {freq}  |  Dot size proportional to article count",
             ha="center", fontsize=7, color="#7f8c8d")

    safe = figure.replace(" ", "_").replace(".", "")
    out  = out_dir / f"sentiment_{safe}_{freq}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out}")

# -- Comparison chart ----------------------------------------------------------

def plot_comparison(
    df: pd.DataFrame,
    figures: list[str],
    freq: str,
    out_dir: Path,
    events: list[dict],
) -> None:
    print("Building comparison chart...")
    valid: list[str] = []
    series_dict: dict[str, pd.Series] = {}

    for fig in figures:
        agg = aggregate(df, fig, freq)
        if agg.empty or len(agg) < 3:
            continue
        valid.append(fig)
        series_dict[fig] = agg["mean_sentiment"]

    if len(valid) < 2:
        print("  (!)  Need >= 2 figures with data for comparison chart")
        return

    fig_obj, ax = plt.subplots(figsize=(16, 7), facecolor="#fafaf8")
    ax.set_facecolor("#f5f5f0")
    ax.axhline(0, color="#95a5a6", linewidth=0.8)

    all_dates = []
    for i, figure_name in enumerate(valid):
        series = series_dict[figure_name]
        dates  = series.index.to_pydatetime()
        vals   = smooth(series)
        color  = FIGURE_COLORS[i % len(FIGURE_COLORS)]
        ax.plot(dates, vals, color=color, linewidth=2,
                label=figure_name, alpha=0.85)
        all_dates.extend(dates)

    if all_dates:
        add_event_lines(ax, events,
                        date_range=(min(all_dates), max(all_dates)),
                        label_offset=0.03)

    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Compound Sentiment (smoothed)", fontsize=10)
    ax.set_title("Comparative Newspaper Sentiment: Key Historical Figures",
                 fontsize=14, fontweight="bold", color="#2c3e50")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.8)
    ax.grid(alpha=0.25, linestyle=":")

    out = out_dir / f"sentiment_comparison_{freq}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig_obj)
    print(f"  Saved -> {out}")

# -- Heatmap -------------------------------------------------------------------

def plot_heatmap(df: pd.DataFrame, figures: list[str], out_dir: Path) -> None:
    print("Building sentiment heatmap...")
    rows: dict = {}
    for fig in figures:
        col = f"mentions_{fig}"
        sub = df[df[col]].copy()
        if sub.empty:
            continue
        sub["year"] = sub["date"].dt.year
        rows[fig]   = sub.groupby("year")["sentiment"].mean()

    if not rows:
        return

    combined = pd.DataFrame(rows).T.sort_index()
    if combined.empty:
        return

    fig_obj, ax = plt.subplots(
        figsize=(max(10, len(combined.columns) * 0.6),
                 max(4,  len(combined)         * 0.7)),
        facecolor="#fafaf8",
    )
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#c0392b", "#f0f0f0", "#27ae60"]
    )
    im = ax.imshow(combined.values, aspect="auto", cmap=cmap, vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(len(combined.columns)))
    ax.set_xticklabels(combined.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(combined.index)))
    ax.set_yticklabels(combined.index, fontsize=9)

    for r in range(len(combined.index)):
        for c in range(len(combined.columns)):
            val = combined.values[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                        fontsize=6.5,
                        color="black" if abs(val) < 0.3 else "white")

    plt.colorbar(im, ax=ax, label="Mean Compound Sentiment", shrink=0.7)
    ax.set_title("Annual Mean Sentiment by Historical Figure",
                 fontsize=13, fontweight="bold", pad=10)

    out = out_dir / "sentiment_heatmap_annual.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig_obj)
    print(f"  Saved -> {out}")

# -- CSV export ----------------------------------------------------------------

def export_csv(df: pd.DataFrame, figures: list[str], freq: str, out_dir: Path) -> None:
    rows = []
    for fig in figures:
        agg = aggregate(df, fig, freq)
        if agg.empty:
            continue
        agg["figure"] = fig
        rows.append(agg.reset_index())

    if not rows:
        return
    out  = pd.concat(rows, ignore_index=True)
    path = out_dir / f"sentiment_timeseries_{freq}.csv"
    out.to_csv(path, index=False)
    print(f"  CSV exported -> {path}")

# -- Top articles sampler ------------------------------------------------------

def print_top_articles(df: pd.DataFrame, figure: str, n: int = 5) -> None:
    col = f"mentions_{figure}"
    if col not in df.columns:
        return
    sub = df[df[col]].copy()
    if sub.empty:
        return

    print(f"\n-- Most POSITIVE articles mentioning {figure} --")
    for _, row in sub.nlargest(n, "sentiment").iterrows():
        print(f"  [{row['date'].date()}] {row.get('newspaper_name', '?')} "
              f"(score={row['sentiment']:+.3f})")
        print(f"    '{row['raw_text'][:200].replace(chr(10), ' ')}...'")

    print(f"\n-- Most NEGATIVE articles mentioning {figure} --")
    for _, row in sub.nsmallest(n, "sentiment").iterrows():
        print(f"  [{row['date'].date()}] {row.get('newspaper_name', '?')} "
              f"(score={row['sentiment']:+.3f})")
        print(f"    '{row['raw_text'][:200].replace(chr(10), ' ')}...'")

# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    # ---- Configuration -------------------------------------------------------
    # Figures, aliases, events, and lexicon are all defined in config.py.
    # Edit that file to add or change anything -- no changes needed here.

    # Path to the data file (relative to this script)
    DATA_FILE = Path(__file__).parent / "AmericanStories_Master.parquet"

    # Time aggregation window: "ME" = monthly, "QE" = quarterly, "YE" = yearly
    FREQ = "QE"

    # Output directory for charts, CSV, and JSON (relative to this script)
    OUT_DIR = Path(__file__).parent / "sentiment_output"

    # Set True to also print the most positive/negative article excerpts per figure
    SAMPLE_ARTICLES = False

    # Set True to skip individual per-figure charts (faster for large figure lists)
    SKIP_INDIVIDUAL_CHARTS = False

    # Set True to apply OCR cleaning to raw_text before sentiment scoring.
    # Corrects long-s/f confusion (faid->said), archaic spellings, hyphenation
    # artifacts, and other common digitization errors. Adds processing time
    # proportional to corpus size. See ocr_cleaner.py for details.
    CLEAN_OCR = True

    # ---- Run -----------------------------------------------------------------

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUT_DIR.resolve()}")

    df = load_data(DATA_FILE)

    if CLEAN_OCR:
        print("Applying OCR cleaning to raw_text...")
        df["raw_text"] = clean_dataframe_column(df["raw_text"])
        print("  OCR cleaning complete.")

    df = detect_mentions(df, FIGURES)
    df = compute_sentiment(df)

    if not SKIP_INDIVIDUAL_CHARTS:
        for fig in FIGURES:
            print(f"\nPlotting {fig}...")
            plot_figure_timeseries(df, fig, FREQ, OUT_DIR, EVENTS)

    plot_comparison(df, FIGURES, FREQ, OUT_DIR, EVENTS)
    plot_heatmap(df, FIGURES, OUT_DIR)
    export_csv(df, FIGURES, FREQ, OUT_DIR)

    print("\nBuilding web app JSON...")
    write_json(assemble_json(df, FIGURES, FREQ), OUT_DIR)

    if SAMPLE_ARTICLES:
        for fig in FIGURES:
            print_top_articles(df, fig)

    print(f"\nOK Done. All outputs in: {OUT_DIR.resolve()}")
