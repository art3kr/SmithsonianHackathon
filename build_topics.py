"""
build_topics.py
===============
Runs LDA topic modeling on the article corpus and produces two outputs:

  1. sentiment_output/topics_data.json
       - topic definitions (top words per topic)
       - per-figure topic distribution
       - topic prevalence over time
       - figure-topic association scores

Run:
    python build_topics.py

Dependencies (install if missing):
    pip install scikit-learn --break-system-packages
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import FIGURES, build_mention_regex, build_analyzer, score_article

warnings.filterwarnings("ignore")

# ── Topic labels (manually assigned after inspection — edit as needed) ────────
# These are educated guesses based on early American political/social topics.
# After running, inspect the top words per topic and update these labels.
TOPIC_LABELS = [
    "Banking & Finance",
    "War & Military",
    "Slavery & Abolition",
    "Elections & Politics",
    "Western Expansion",
    "Trade & Commerce",
    "Foreign Affairs",
    "Law & Congress",
    "Native Affairs",
    "States & Union",
]

# Stop words relevant to period newspapers (supplement sklearn's list)
EXTRA_STOPWORDS = [
    "said", "shall", "would", "could", "will", "may", "must", "upon",
    "also", "even", "yet", "much", "well", "now", "been", "have", "has",
    "had", "was", "were", "the", "and", "that", "this", "with", "from",
    "not", "but", "for", "are", "which", "their", "they", "them", "its",
    "his", "her", "our", "your", "one", "two", "three", "mr", "mrs",
    "gen", "col", "gov", "hon", "esq", "per", "viz", "etc",
    # Common OCR garbage tokens
    "ihe", "ihat", "ihis", "tlie", "tbe", "tho", "tliat",
]


def build_topics(
    parquet_path: Path,
    out_dir: Path,
    figures: list[str],
    n_topics: int      = 10,
    n_top_words: int   = 15,
    max_articles: int  = 100_000,  # cap to keep LDA tractable
    sample_seed: int   = 42,
):
    try:
        from sklearn.decomposition import LatentDirichletAllocation
        from sklearn.feature_extraction.text import CountVectorizer
    except ImportError:
        print("ERROR: scikit-learn not installed.")
        print("Run: pip install scikit-learn --break-system-packages")
        return

    # ── Load parquet ──────────────────────────────────────────────────────────
    print(f"Reading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path, columns=["date", "raw_text"])
    df["date"]     = pd.to_datetime(df["date"], errors="coerce")
    df             = df.dropna(subset=["date"])
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df["year"]     = df["date"].dt.year
    print(f"  Loaded {len(df):,} rows")

    # Sample if corpus is large
    if len(df) > max_articles:
        df = df.sample(max_articles, random_state=sample_seed)
        print(f"  Sampled down to {max_articles:,} articles for LDA")

    # ── Detect figure mentions ────────────────────────────────────────────────
    print("Detecting figure mentions...")
    patterns = build_mention_regex(figures)
    texts = df["raw_text"].tolist()
    for fig, pat in patterns.items():
        df[f"m_{fig}"] = [bool(pat.search(t)) for t in texts]

    # ── Fit LDA ───────────────────────────────────────────────────────────────
    print(f"Fitting LDA with {n_topics} topics...")
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = list(ENGLISH_STOP_WORDS) + EXTRA_STOPWORDS

    vec = CountVectorizer(
        max_df=0.90,        # ignore tokens in >90% of docs (too common)
        min_df=5,           # ignore tokens in <5 docs (too rare / OCR noise)
        max_features=8000,
        stop_words=stop,
        token_pattern=r"[a-zA-Z]{3,}",  # only alphabetic tokens ≥3 chars
        ngram_range=(1, 2),
    )
    dtm = vec.fit_transform(texts)
    print(f"  Vocabulary size: {len(vec.get_feature_names_out()):,}")

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=20,
        learning_method="online",
        random_state=sample_seed,
        n_jobs=-1,
    )
    doc_topics = lda.fit_transform(dtm)   # shape: (n_docs, n_topics)
    print("  LDA fit complete")

    feature_names = vec.get_feature_names_out()

    # ── Topic definitions ─────────────────────────────────────────────────────
    topic_defs = []
    for t_idx, topic_vec in enumerate(lda.components_):
        top_idx  = topic_vec.argsort()[-n_top_words:][::-1]
        top_words = [{"word": feature_names[i], "weight": round(float(topic_vec[i]), 2)}
                     for i in top_idx]
        label = TOPIC_LABELS[t_idx] if t_idx < len(TOPIC_LABELS) else f"Topic {t_idx+1}"
        topic_defs.append({
            "id":        t_idx,
            "label":     label,
            "top_words": top_words,
        })

    # ── Per-figure topic distribution ─────────────────────────────────────────
    print("Computing per-figure topic distributions...")
    figure_topics = {}
    for fig in figures:
        col = f"m_{fig}"
        if col not in df.columns:
            continue
        fig_mask = df[col].values
        if not fig_mask.any():
            continue
        fig_doc_topics = doc_topics[fig_mask]
        mean_dist = fig_doc_topics.mean(axis=0)
        figure_topics[fig] = [round(float(v), 4) for v in mean_dist]

    # ── Topic prevalence over time ────────────────────────────────────────────
    print("Computing topic prevalence by year...")
    df["dominant_topic"] = doc_topics.argmax(axis=1)
    by_year = {}
    for yr, grp in df.groupby("year"):
        tc = grp["dominant_topic"].value_counts()
        total = len(grp)
        by_year[int(yr)] = {int(t): round(int(c)/total*100, 1) for t, c in tc.items()}

    # ── Figure-topic heatmap (normalised association score) ───────────────────
    fig_topic_heatmap = {}
    for fig in figures:
        col = f"m_{fig}"
        if col not in df.columns or not df[col].any():
            continue
        fig_mask    = df[col].values
        no_fig_mask = ~fig_mask
        if not no_fig_mask.any():
            continue
        fig_mean   = doc_topics[fig_mask].mean(axis=0)
        other_mean = doc_topics[no_fig_mask].mean(axis=0)
        # Score = how much more this topic appears in fig articles vs. overall
        score = fig_mean / (other_mean + 1e-9)
        fig_topic_heatmap[fig] = [round(float(v), 3) for v in score]

    output = {
        "topics":          topic_defs,
        "figure_topics":   figure_topics,      # fig -> mean topic distribution
        "figure_heatmap":  fig_topic_heatmap,  # fig -> relative topic affinity
        "by_year":         by_year,            # year -> {topic_id: pct}
        "n_topics":        n_topics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "topics_data.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    size_kb = path.stat().st_size / 1024
    print(f"\nOK  Topics data -> {path}  ({size_kb:.0f} KB)")
    print(f"    {n_topics} topics, {len(figure_topics)} figures")
    print("\nTop words per topic:")
    for t in topic_defs:
        words = ", ".join(w["word"] for w in t["top_words"][:8])
        print(f"  [{t['id']}] {t['label']}: {words}")
    print("\nNote: review top words above and update TOPIC_LABELS in build_topics.py")


if __name__ == "__main__":
    HERE = Path(__file__).parent

    PARQUET_FILE  = HERE / "AmericanStories_Master.parquet"
    OUT_DIR       = HERE / "sentiment_output"
    N_TOPICS      = 10     # number of LDA topics to fit
    N_TOP_WORDS   = 15     # words per topic to export
    MAX_ARTICLES  = 100_000  # cap for LDA tractability

    build_topics(
        parquet_path = PARQUET_FILE,
        out_dir      = OUT_DIR,
        figures      = FIGURES,
        n_topics     = N_TOPICS,
        n_top_words  = N_TOP_WORDS,
        max_articles = MAX_ARTICLES,
    )
