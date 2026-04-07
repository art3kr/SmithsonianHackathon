"""
build_network.py
================
Builds a figure co-mention network from the parquet dataset.

An edge between two figures is created whenever both appear in the same
article. Edge weight = number of co-mentioning articles. Node size is
proportional to total article mentions. Node color reflects overall
mean sentiment for that figure.

Produces: sentiment_output/network_data.json

Run:
    python build_network.py
"""

import json
import warnings
from itertools import combinations
from pathlib import Path

import pandas as pd

from config import FIGURES, build_mention_regex, build_analyzer, score_article

warnings.filterwarnings("ignore")


def build_network(
    parquet_path: Path,
    out_dir: Path,
    figures: list[str],
    min_edge_weight: int = 3,   # ignore edges with fewer than N co-mentions
):
    # ── Load parquet ──────────────────────────────────────────────────────────
    print(f"Reading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path, columns=["date", "raw_text", "state", "newspaper_name"])
    df["date"]     = pd.to_datetime(df["date"], errors="coerce")
    df             = df.dropna(subset=["date"])
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df["year"]     = df["date"].dt.year
    print(f"  Loaded {len(df):,} rows")

    # ── Detect mentions ───────────────────────────────────────────────────────
    print("Detecting mentions...")
    patterns = build_mention_regex(figures)
    texts = df["raw_text"].tolist()
    for fig, pat in patterns.items():
        df[f"m_{fig}"] = [bool(pat.search(t)) for t in texts]
        print(f"  {fig}: {df[f'm_{fig}'].sum():,}")

    # ── Score sentiment for articles mentioning any figure ────────────────────
    any_col = [f"m_{fig}" for fig in figures]
    mask = df[any_col].any(axis=1)
    df_sub = df[mask].copy()
    print(f"Scoring sentiment for {len(df_sub):,} articles...")
    analyzer = build_analyzer()
    df_sub["sentiment"] = [score_article(t, analyzer) for t in df_sub["raw_text"]]

    # ── Node stats ────────────────────────────────────────────────────────────
    nodes = []
    for fig in figures:
        col = f"m_{fig}"
        sub = df_sub[df_sub[col]]
        if sub.empty:
            continue
        nodes.append({
            "id":             fig,
            "article_count":  int(sub[col].sum()),
            "mean_sentiment": round(float(sub["sentiment"].mean()), 4),
        })

    # ── Edge stats (co-mentions) ──────────────────────────────────────────────
    print("Computing co-mention edges...")
    edges = []
    valid_figs = [n["id"] for n in nodes]
    for fig_a, fig_b in combinations(valid_figs, 2):
        col_a, col_b = f"m_{fig_a}", f"m_{fig_b}"
        co = df_sub[df_sub[col_a] & df_sub[col_b]]
        w = len(co)
        if w < min_edge_weight:
            continue
        mean_sent = round(float(co["sentiment"].mean()), 4) if not co.empty else 0.0
        edges.append({
            "source":         fig_a,
            "target":         fig_b,
            "weight":         w,
            "mean_sentiment": mean_sent,
        })

    # ── Year-sliced edge data (for time animation) ────────────────────────────
    print("Computing year-sliced edges...")
    years = sorted(df_sub["year"].dropna().unique().astype(int).tolist())
    by_year = {}
    for yr in years:
        yr_df = df_sub[df_sub["year"] == yr]
        yr_edges = []
        for fig_a, fig_b in combinations(valid_figs, 2):
            col_a, col_b = f"m_{fig_a}", f"m_{fig_b}"
            co = yr_df[yr_df[col_a] & yr_df[col_b]]
            if len(co) < 1:
                continue
            yr_edges.append({
                "source": fig_a,
                "target": fig_b,
                "weight": int(len(co)),
            })
        if yr_edges:
            by_year[str(yr)] = yr_edges

    output = {
        "nodes":    nodes,
        "edges":    edges,
        "by_year":  by_year,
        "years":    [str(y) for y in years],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "network_data.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    size_kb = path.stat().st_size / 1024
    print(f"\nOK  Network data -> {path}  ({size_kb:.0f} KB)")
    print(f"    {len(nodes)} nodes, {len(edges)} edges (min weight {min_edge_weight})")


if __name__ == "__main__":
    HERE = Path(__file__).parent

    PARQUET_FILE    = HERE / "AmericanStories_Master.parquet"
    OUT_DIR         = HERE / "sentiment_output"
    MIN_EDGE_WEIGHT = 3   # minimum co-mentions to draw an edge

    build_network(
        parquet_path    = PARQUET_FILE,
        out_dir         = OUT_DIR,
        figures         = FIGURES,
        min_edge_weight = MIN_EDGE_WEIGHT,
    )
