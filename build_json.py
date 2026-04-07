"""
build_json.py
=============
Builds sentiment_data.json for the web app from an existing CSV,
without re-running the full sentiment analysis pipeline.

Uses:
  - sentiment_timeseries_QE.csv  -- aggregated stats from a previous run
  - AmericanStories_Master.parquet -- source text, for article snippets only

All shared configuration (figures, aliases, events, lexicon) is imported
from config.py. To add figures, nicknames, or events, edit that file.

Run:
    python build_json.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    FIGURES,
    EVENTS,
    build_mention_regex,
    build_analyzer,
    score_article,
    assemble_json,
    write_json,
)
from ocr_cleaner import clean_dataframe_column

warnings.filterwarnings("ignore")


def build_json_from_csv(
    parquet_path: Path,
    csv_path: Path,
    out_dir: Path,
    figures: list[str],
    freq: str,
    snippet_len: int   = 300,
    snippets_each: int = 2,
    clean_ocr: bool    = False,
) -> None:
    # -- Step 1: Load and validate the CSV ------------------------------------
    print(f"Reading CSV: {csv_path}")
    csv = pd.read_csv(csv_path, parse_dates=["date"])

    required = {"date", "figure", "mean_sentiment", "article_count",
                "positive_pct", "negative_pct", "neutral_pct"}
    missing = required - set(csv.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    figures_in_csv = set(csv["figure"].unique())
    figures_to_use = [f for f in figures if f in figures_in_csv]
    skipped        = [f for f in figures if f not in figures_in_csv]
    if skipped:
        print(f"  (!) Not found in CSV, skipping: {skipped}")
    print(f"  Figures found: {len(figures_to_use)}")

    # -- Step 2: Load only the columns we need from the parquet ---------------
    print(f"Reading parquet (text columns only): {parquet_path}")
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "newspaper_name", "state", "raw_text"],
    )
    df["date"]     = pd.to_datetime(df["date"], errors="coerce")
    df             = df.dropna(subset=["date"])
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    print(f"  Loaded {len(df):,} rows")

    if clean_ocr:
        print("  Applying OCR cleaning to raw_text...")
        df["raw_text"] = clean_dataframe_column(df["raw_text"])
        print("  OCR cleaning complete.")

    # -- Step 3: Build mention index and score only matched articles -----------
    print("Building mention index...")
    patterns = build_mention_regex(figures_to_use)
    texts    = df["raw_text"].tolist()

    mention_mask: dict[str, list[bool]] = {}
    for fig, pat in patterns.items():
        mention_mask[fig] = [bool(pat.search(t)) for t in texts]
        print(f"  {fig}: {sum(mention_mask[fig]):,} articles")

    any_mention = [
        any(mention_mask[fig][i] for fig in figures_to_use)
        for i in range(len(df))
    ]
    df_sub = df[any_mention].copy()
    print(f"  Scoring sentiment for {len(df_sub):,} articles "
          f"({len(df_sub) / len(df) * 100:.1f}% of corpus)...")

    analyzer = build_analyzer()
    df_sub["sentiment"] = [score_article(t, analyzer) for t in df_sub["raw_text"]]

    # Attach mention flags to the scored subset
    sub_indices = [i for i, v in enumerate(any_mention) if v]
    for fig in figures_to_use:
        df_sub[f"mentions_{fig}"] = [mention_mask[fig][i] for i in sub_indices]

    # -- Step 4: Substitute CSV stats into the assembled JSON -----------------
    # assemble_json() normally computes stats from the df itself, but here we
    # want the stats to come from the CSV (they are already correct) and only
    # use df_sub for snippet retrieval.  We do this by constructing the output
    # dict directly, mirroring assemble_json()'s structure but pulling
    # mean_sentiment / article_count / *_pct from the CSV rows.

    import json

    freq_char = freq[0]
    df_sub["period"] = df_sub["date"].dt.to_period(freq_char)

    output: dict = {"figures": {}, "events": [ev.copy() for ev in EVENTS]}

    for fig in figures_to_use:
        fig_csv  = csv[csv["figure"] == fig].sort_values("date")
        fig_arts = df_sub[df_sub[f"mentions_{fig}"]].copy()
        fig_arts["period"] = fig_arts["date"].dt.to_period(freq_char)

        periods = []
        for _, csv_row in fig_csv.iterrows():
            period_label = pd.Period(csv_row["date"], freq=freq_char)
            period_arts  = fig_arts[fig_arts["period"] == period_label]

            cols    = ["date", "newspaper_name", "state", "sentiment", "raw_text"]
            top_pos = period_arts.nlargest(snippets_each, "sentiment")[cols]
            top_neg = period_arts.nsmallest(snippets_each, "sentiment")[cols]

            def make_snippets(rows):
                result = []
                for _, r in rows.iterrows():
                    result.append({
                        "date":      str(r["date"].date()),
                        "newspaper": str(r.get("newspaper_name", "Unknown")),
                        "state":     str(r.get("state", "")),
                        "score":     round(float(r["sentiment"]), 3),
                        "snippet":   r["raw_text"][:snippet_len].replace("\n", " ").strip(),
                    })
                return result

            periods.append({
                "date":           str(csv_row["date"].date()),
                "mean_sentiment": round(float(csv_row["mean_sentiment"]), 4),
                "article_count":  int(csv_row["article_count"]),
                "positive_pct":   round(float(csv_row["positive_pct"]), 1),
                "negative_pct":   round(float(csv_row["negative_pct"]), 1),
                "neutral_pct":    round(float(csv_row["neutral_pct"]), 1),
                "top_positive":   make_snippets(top_pos),
                "top_negative":   make_snippets(top_neg),
            })

        # Compute regional sentiment from the scored article subset
        by_state = []
        state_arts = fig_arts[fig_arts["state"].notna() & (fig_arts["state"].str.strip() != "")]
        if not state_arts.empty:
            grp = state_arts.groupby("state")["sentiment"].agg(
                mean_sentiment="mean", article_count="count"
            ).reset_index()
            grp["mean_sentiment"] = grp["mean_sentiment"].round(4)
            grp["article_count"]  = grp["article_count"].astype(int)
            by_state = grp.to_dict(orient="records")

        output["figures"][fig] = {"periods": periods, "by_state": by_state}

    # -- Step 5: Write --------------------------------------------------------
    write_json(output, out_dir)


# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    HERE = Path(__file__).parent

    # ---- Configuration -------------------------------------------------------
    # Figures, aliases, events, and lexicon are all defined in config.py.
    # Edit that file to add or change anything -- no changes needed here.

    PARQUET_FILE = HERE / "AmericanStories_Master.parquet"

    # Change the filename if you used a different aggregation window
    CSV_FILE     = HERE / "sentiment_output" / "sentiment_timeseries_QE.csv"

    OUT_DIR      = HERE / "sentiment_output"

    # Must match the window used when the CSV was generated
    FREQ         = "QE"   # "QE" = quarterly, "ME" = monthly, "YE" = yearly

    SNIPPET_LEN   = 300
    SNIPPETS_EACH = 2

    # Set True to apply OCR cleaning to raw_text before scoring snippets.
    # Corrects long-s/f confusion (faid->said), archaic spellings, hyphenation
    # artifacts, and other common digitization errors. See ocr_cleaner.py.
    CLEAN_OCR = True

    # ---- Run -----------------------------------------------------------------

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_json_from_csv(
        parquet_path  = PARQUET_FILE,
        csv_path      = CSV_FILE,
        out_dir       = OUT_DIR,
        figures       = FIGURES,
        freq          = FREQ,
        snippet_len   = SNIPPET_LEN,
        snippets_each = SNIPPETS_EACH,
        clean_ocr     = CLEAN_OCR,
    )
