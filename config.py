"""
config.py
=========
Single source of truth for all shared configuration and utility functions
used by historical_sentiment_analysis.py and build_json.py.

To add a figure:       add to FIGURES and ALIASES
To add a nickname:     add to ALIASES
To add a historical event: add to EVENTS
"""

import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Figures ───────────────────────────────────────────────────────────────────

FIGURES: list[str] = [
    # Founding generation
    "George Washington",
    "John Adams",
    "Thomas Jefferson",
    "Alexander Hamilton",
    "Benjamin Franklin",
    "James Madison",
    "James Monroe",
    "Aaron Burr",
    "John Jay",
    "Marquis de Lafayette",
    # Next generation / Antebellum
    "John Quincy Adams",
    "Andrew Jackson",
    "Martin Van Buren",
    "Henry Clay",
    "Daniel Webster",
    "John C. Calhoun",
    "William Henry Harrison",
    "James K. Polk",
]

# ── Aliases ───────────────────────────────────────────────────────────────────

# Maps every known nickname / alternate spelling -> canonical name.
# Includes positive, negative, and satirical nicknames as they all
# appeared in period press.
ALIASES: dict[str, str] = {
    # Washington — positive & critical
    "Washington":                    "George Washington",
    "Gen. Washington":               "George Washington",
    "General Washington":            "George Washington",
    "His Excellency":                "George Washington",
    "Father of His Country":         "George Washington",
    "Stepfather of His Country":     "George Washington",  # anti-Federalist jab
    "King George":                   "George Washington",  # monarchist accusations

    # John Adams — mostly derisive
    "John Adams":                    "John Adams",
    "Mr. Adams":                     "John Adams",
    "His Rotundity":                 "John Adams",         # mocking weight & pretension
    "The Duke of Braintree":         "John Adams",         # aristocratic pretension
    "Bonny Johnny":                  "John Adams",         # sardonic Federalist press
    "His Highness":                  "John Adams",         # anti-monarchist mockery

    # Jefferson — Federalist attacks
    "Jefferson":                     "Thomas Jefferson",
    "Mr. Jefferson":                 "Thomas Jefferson",
    "Sage of Monticello":            "Thomas Jefferson",
    "Long Tom":                      "Thomas Jefferson",   # reference to his height
    "Mad Tom":                       "Thomas Jefferson",   # Federalist papers, radical label
    "The Negro President":           "Thomas Jefferson",   # Federalist electoral attack

    # Madison — size-based mockery
    "Madison":                       "James Madison",
    "Mr. Madison":                   "James Madison",
    "Father of the Constitution":    "James Madison",
    "Little Jemmy":                  "James Madison",      # mocking his short stature
    "The Withered Little Apple-John":"James Madison",      # Washington Irving insult

    # Monroe
    "Monroe":                        "James Monroe",
    "Mr. Monroe":                    "James Monroe",

    # Hamilton — enemies and admirers alike
    "Hamilton":                      "Alexander Hamilton",
    "Gen. Hamilton":                 "Alexander Hamilton",
    "The Little Lion":               "Alexander Hamilton", # double-edged
    "The Bastard Brat":              "Alexander Hamilton", # John Adams's phrase

    # Franklin
    "Franklin":                      "Benjamin Franklin",
    "Dr. Franklin":                  "Benjamin Franklin",

    # Jay
    "Jay":                           "John Jay",
    "Chief Justice Jay":             "John Jay",

    # Burr
    "Burr":                          "Aaron Burr",
    "Col. Burr":                     "Aaron Burr",

    # Lafayette
    "Lafayette":                     "Marquis de Lafayette",
    "Gen. Lafayette":                "Marquis de Lafayette",
    "General Lafayette":             "Marquis de Lafayette",

    # Van Buren — richest set of negative nicknames
    "Van Buren":                     "Martin Van Buren",
    "MVB":                           "Martin Van Buren",
    "Little Magician":               "Martin Van Buren",
    "The Sly Fox":                   "Martin Van Buren",
    "Red Fox of Kinderhook":         "Martin Van Buren",
    "The Red Fox":                   "Martin Van Buren",
    "King Martin the First":         "Martin Van Buren",   # Whig monarchist attack
    "The Enchanter":                 "Martin Van Buren",
    "Martin Van Ruin":               "Martin Van Buren",   # Panic of 1837 press
    "Van Ruin":                      "Martin Van Buren",

    # Jackson — Whig opposition attacks
    "Jackson":                       "Andrew Jackson",
    "Old Hickory":                   "Andrew Jackson",
    "Gen. Jackson":                  "Andrew Jackson",
    "General Jackson":               "Andrew Jackson",
    "King Andrew":                   "Andrew Jackson",     # Whig tyranny accusation
    "King Andrew the First":         "Andrew Jackson",
    "The Tyrant":                    "Andrew Jackson",
    "Sharp Knife":                   "Andrew Jackson",     # Native American term, negative press

    # John Quincy Adams
    "J.Q. Adams":                    "John Quincy Adams",
    "Old Man Eloquent":              "John Quincy Adams",  # double-edged
    "The Puritan":                   "John Quincy Adams",
    "The Accidental President":      "John Quincy Adams",  # corrupt bargain accusations

    # Clay — Jackson loyalist attacks
    "Clay":                          "Henry Clay",
    "Harry of the West":             "Henry Clay",
    "The Great Compromiser":         "Henry Clay",
    "The Great Pacificator":         "Henry Clay",
    "The Judas of the West":         "Henry Clay",         # Jackson men after 1824 bargain

    # Webster
    "Webster":                       "Daniel Webster",

    # Calhoun — rigid ideologue label
    "Calhoun":                       "John C. Calhoun",
    "Cast-Iron Man":                 "John C. Calhoun",
    "The Cast-Iron Politician":      "John C. Calhoun",

    # Harrison — Democratic attacks on his age and record
    "Harrison":                      "William Henry Harrison",
    "Old Tippecanoe":                "William Henry Harrison",
    "Gen. Harrison":                 "William Henry Harrison",
    "Granny Harrison":               "William Henry Harrison", # too old/feeble attacks
    "The Petticoat General":         "William Henry Harrison", # cowardice allegations

    # Polk
    "Polk":                          "James K. Polk",
    "Young Hickory":                 "James K. Polk",
}

# ── Events ────────────────────────────────────────────────────────────────────

EVENTS: list[dict] = [
    # Constitution & founding framework
    {"date": "1787-09-17", "label": "Constitution signed",               "color": "#1a5276"},
    {"date": "1788-06-21", "label": "Constitution ratified",             "color": "#1a5276"},
    {"date": "1789-04-30", "label": "Washington inaugurated",            "color": "#1a5276"},
    {"date": "1789-09-24", "label": "Judiciary Act / Supreme Court",     "color": "#1a5276"},
    {"date": "1791-12-15", "label": "Bill of Rights ratified",           "color": "#1a5276"},

    # Northwest Territory & early statehood
    {"date": "1787-07-13", "label": "Northwest Ordinance",               "color": "#117a65"},
    {"date": "1791-03-04", "label": "Vermont statehood",                 "color": "#117a65"},
    {"date": "1792-06-01", "label": "Kentucky statehood",                "color": "#117a65"},
    {"date": "1796-06-01", "label": "Tennessee statehood",               "color": "#117a65"},
    {"date": "1803-03-01", "label": "Ohio statehood",                    "color": "#117a65"},
    {"date": "1816-12-11", "label": "Indiana statehood",                 "color": "#117a65"},
    {"date": "1817-12-10", "label": "Mississippi statehood",             "color": "#117a65"},
    {"date": "1818-12-03", "label": "Illinois statehood",                "color": "#117a65"},
    {"date": "1819-12-14", "label": "Alabama statehood",                 "color": "#117a65"},

    # Washington administration
    {"date": "1791-12-12", "label": "First Bank of U.S. chartered",      "color": "#2471a3"},
    {"date": "1793-03-04", "label": "Washington 2nd term",               "color": "#1a5276"},
    {"date": "1794-08-07", "label": "Whiskey Rebellion",                 "color": "#c0392b"},
    {"date": "1795-08-03", "label": "Treaty of Greenville",              "color": "#27ae60"},
    {"date": "1796-09-19", "label": "Washington Farewell Address",       "color": "#1a5276"},

    # Adams administration
    {"date": "1797-03-04", "label": "Adams inaugurated",                 "color": "#2471a3"},
    {"date": "1797-10-18", "label": "XYZ Affair revealed",               "color": "#8e44ad"},
    {"date": "1798-07-14", "label": "Alien & Sedition Acts",             "color": "#8e44ad"},

    # First Barbary War
    {"date": "1801-05-14", "label": "First Barbary War begins",          "color": "#c0392b"},
    {"date": "1805-06-10", "label": "First Barbary War ends",            "color": "#27ae60"},

    # Jefferson administration
    {"date": "1800-11-17", "label": "Jefferson elected (tie)",           "color": "#27ae60"},
    {"date": "1801-03-04", "label": "Jefferson inaugurated",             "color": "#27ae60"},
    {"date": "1803-04-30", "label": "Louisiana Purchase",                "color": "#27ae60"},
    {"date": "1804-05-14", "label": "Lewis & Clark Expedition departs",  "color": "#27ae60"},
    {"date": "1804-07-11", "label": "Hamilton-Burr duel",                "color": "#c0392b"},
    {"date": "1805-03-04", "label": "Jefferson 2nd term",                "color": "#27ae60"},
    {"date": "1806-09-23", "label": "Lewis & Clark returns",             "color": "#27ae60"},
    {"date": "1807-06-22", "label": "Chesapeake-Leopard Affair",         "color": "#c0392b"},
    {"date": "1807-12-22", "label": "Embargo Act",                       "color": "#8e44ad"},

    # Madison administration & Tecumseh's War
    {"date": "1809-03-04", "label": "Madison inaugurated",               "color": "#2980b9"},
    {"date": "1811-11-07", "label": "Battle of Tippecanoe",              "color": "#c0392b"},
    {"date": "1812-06-18", "label": "War of 1812 declared",              "color": "#c0392b"},
    {"date": "1813-03-04", "label": "Madison 2nd term",                  "color": "#2980b9"},
    {"date": "1813-10-05", "label": "Tecumseh killed / Battle of Thames","color": "#c0392b"},
    {"date": "1814-08-24", "label": "Washington D.C. burned",            "color": "#c0392b"},
    {"date": "1814-12-24", "label": "Treaty of Ghent",                   "color": "#27ae60"},
    {"date": "1815-01-08", "label": "Battle of New Orleans",             "color": "#e07b39"},

    # Second Barbary War
    {"date": "1815-05-20", "label": "Second Barbary War begins",         "color": "#c0392b"},
    {"date": "1815-06-30", "label": "Second Barbary War ends",           "color": "#27ae60"},

    # Monroe administration
    {"date": "1817-03-04", "label": "Monroe inaugurated",                "color": "#117a65"},
    {"date": "1817-04-28", "label": "Rush-Bagot Agreement",              "color": "#27ae60"},
    {"date": "1818-10-20", "label": "Convention of 1818 (border)",       "color": "#27ae60"},
    {"date": "1819-02-22", "label": "Adams-Onis Treaty signed",          "color": "#27ae60"},
    {"date": "1820-03-03", "label": "Missouri Compromise",               "color": "#8e44ad"},
    {"date": "1821-03-05", "label": "Monroe 2nd term",                   "color": "#117a65"},
    {"date": "1821-02-22", "label": "Adams-Onis Treaty ratified",        "color": "#27ae60"},
    {"date": "1823-12-02", "label": "Monroe Doctrine",                   "color": "#117a65"},

    # J.Q. Adams & Jackson era
    {"date": "1825-03-04", "label": "J.Q. Adams inaugurated",            "color": "#b7950b"},
    {"date": "1828-07-04", "label": "Tariff of Abominations",            "color": "#8e44ad"},
    {"date": "1828-11-06", "label": "Jackson elected",                   "color": "#e07b39"},
    {"date": "1829-03-04", "label": "Jackson inaugurated",               "color": "#e07b39"},
    {"date": "1830-05-28", "label": "Indian Removal Act",                "color": "#c0392b"},
    {"date": "1831-08-21", "label": "Nat Turner's Rebellion",            "color": "#c0392b"},
    {"date": "1832-07-10", "label": "Bank veto",                         "color": "#c0392b"},
    {"date": "1832-11-09", "label": "Jackson re-elected",                "color": "#e07b39"},
    {"date": "1833-03-01", "label": "Force Act (Nullification)",         "color": "#8e44ad"},
    {"date": "1835-01-30", "label": "Jackson assassination attempt",     "color": "#c0392b"},
    {"date": "1835-10-02", "label": "Texas Revolution begins",           "color": "#e07b39"},
    {"date": "1836-03-06", "label": "Fall of the Alamo",                 "color": "#c0392b"},
    {"date": "1836-07-11", "label": "Specie Circular",                   "color": "#2471a3"},
    {"date": "1836-12-01", "label": "Van Buren elected",                 "color": "#2980b9"},
    {"date": "1837-03-04", "label": "Van Buren inaugurated",             "color": "#2980b9"},
    {"date": "1837-05-10", "label": "Panic of 1837 begins",              "color": "#c0392b"},
    {"date": "1838-01-01", "label": "Bank suspensions widespread",       "color": "#c0392b"},
    {"date": "1838-09-03", "label": "Frederick Douglass escapes slavery","color": "#8e44ad"},
    {"date": "1840-04-01", "label": "Independent Treasury Act",          "color": "#1a5276"},
    {"date": "1840-11-03", "label": "Harrison elected",                  "color": "#27ae60"},
    {"date": "1841-03-04", "label": "Harrison inaugurated",              "color": "#27ae60"},
]

# ── VADER lexicon ─────────────────────────────────────────────────────────────

PERIOD_LEXICON: dict[str, float] = {
    # Positive period terms
    "gallant":      2.5,  "patriot":    2.8,  "statesman":    2.5,
    "magnanimous":  2.2,  "illustrious":2.5,  "distinguished": 2.0,
    "honorable":    2.0,  "republican": 1.2,  "virtuous":     2.5,
    "glorious":     2.8,  "venerable":  2.0,  "meritorious":  2.2,
    "sagacious":    2.2,  "judicious":  2.0,  "eminent":      2.0,
    "patriotic":    2.5,  "heroic":     2.8,  "faithful":     2.0,
    # Negative period terms
    "demagogue":   -3.0,  "tyrant":    -3.5,  "traitor":     -3.5,
    "despotic":    -3.2,  "corrupt":   -3.0,  "villainous":  -3.2,
    "perfidious":  -3.0,  "ruinous":   -3.5,  "ruin":        -2.5,
    "misrule":     -3.0,  "despotism": -3.2,  "oppressor":   -3.5,
    "swindler":    -3.0,  "coward":    -3.0,  "imbecile":    -2.5,
    "incompetent": -2.5,  "bankrupt":  -2.8,  "panic":       -2.5,
    "usurper":     -3.2,  "scheming":  -2.2,  "cunning":     -1.5,
    "treacherous": -3.5,  "dishonest": -3.0,  "slavish":     -2.0,
    # Neutral/context-heavy
    "bank":         0.0,  "tariff":     0.0,  "nullification": 0.0,
}

# ── Mention regex ─────────────────────────────────────────────────────────────

def build_mention_regex(figures: list[str]) -> dict[str, re.Pattern]:
    """
    Build a compiled regex per canonical figure that matches the full name,
    last name, and all configured aliases. Returns {canonical_name: pattern}.
    """
    patterns: dict[str, list[str]] = defaultdict(list)

    for fig in figures:
        patterns[fig].append(re.escape(fig))
        last = fig.split()[-1]
        if len(last) > 4:
            patterns[fig].append(r"\b" + re.escape(last) + r"\b")

    for alias, canonical in ALIASES.items():
        if canonical in patterns:
            patterns[canonical].append(r"\b" + re.escape(alias) + r"\b")

    compiled: dict[str, re.Pattern] = {}
    for fig, pats in patterns.items():
        seen: list[str] = []
        for p in pats:
            if p not in seen:
                seen.append(p)
        compiled[fig] = re.compile("|".join(seen), re.IGNORECASE)

    return compiled

# ── Sentiment scoring ─────────────────────────────────────────────────────────

def build_analyzer():
    """Return a VADER analyzer extended with the period-appropriate lexicon."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(PERIOD_LEXICON)
    return analyzer

def score_article(text: str, analyzer) -> float:
    """
    Compound sentiment score for one article. Long texts are split into
    300-word chunks and averaged so VADER's local negation scope isn't swamped.
    """
    words = text.split()
    if len(words) <= 300:
        return analyzer.polarity_scores(text)["compound"]
    chunks = [" ".join(words[i:i + 300]) for i in range(0, len(words), 300)]
    return float(np.mean([analyzer.polarity_scores(c)["compound"] for c in chunks]))

# ── Time-series aggregation ───────────────────────────────────────────────────

def aggregate(df: pd.DataFrame, figure: str, freq: str) -> pd.DataFrame:
    """
    For a given figure, return a DataFrame indexed by period end-date with
    columns: mean_sentiment, median_sentiment, article_count,
             positive_pct, negative_pct, neutral_pct.
    """
    col = f"mentions_{figure}"
    sub = df[df[col]].copy()
    if sub.empty:
        return pd.DataFrame()

    sub = sub.set_index("date")
    agg = sub["sentiment"].resample(freq).agg(
        mean_sentiment="mean",
        median_sentiment="median",
        article_count="count",
    )
    agg["positive_pct"] = sub["sentiment"].resample(freq).apply(
        lambda s: (s > 0.05).mean() * 100
    )
    agg["negative_pct"] = sub["sentiment"].resample(freq).apply(
        lambda s: (s < -0.05).mean() * 100
    )
    agg["neutral_pct"] = 100 - agg["positive_pct"] - agg["negative_pct"]
    return agg.dropna(subset=["mean_sentiment"])

# ── JSON assembly ─────────────────────────────────────────────────────────────

def _make_snippets(rows: pd.DataFrame, snippet_len: int) -> list[dict]:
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


def _regional_sentiment(sub: pd.DataFrame) -> list[dict]:
    """
    For a figure's article subset, compute mean sentiment grouped by state.
    Returns a list of {state, mean_sentiment, article_count} dicts,
    excluding rows with missing/empty state values.
    """
    sub = sub[sub["state"].notna() & (sub["state"].str.strip() != "")].copy()
    if sub.empty:
        return []
    grp = sub.groupby("state")["sentiment"].agg(
        mean_sentiment="mean",
        article_count="count",
    ).reset_index()
    grp["mean_sentiment"] = grp["mean_sentiment"].round(4)
    grp["article_count"]  = grp["article_count"].astype(int)
    return grp.to_dict(orient="records")


def assemble_json(
    df: pd.DataFrame,
    figures: list[str],
    freq: str,
    snippet_len: int   = 300,
    snippets_each: int = 2,
) -> dict:
    """
    Build the full JSON structure from a scored, mention-flagged DataFrame.
    df must have columns: date, sentiment, newspaper_name, state, raw_text,
    and a boolean mentions_<figure> column for each figure.

    Called by both historical_sentiment_analysis.py (passing the full
    in-memory df) and build_json.py (passing a pre-filtered subset).

    Output structure per figure:
      periods   - time-series list (one entry per aggregation period)
      by_state  - overall mean sentiment per state across all time
    """
    output: dict = {"figures": {}, "events": [ev.copy() for ev in EVENTS]}

    freq_char = freq[0]  # "Q", "M", or "Y"

    for fig in figures:
        col = f"mentions_{fig}"
        if col not in df.columns:
            continue
        sub = df[df[col]].copy()
        if sub.empty:
            continue

        agg = aggregate(sub.reset_index(drop=True), fig, freq)
        if agg.empty:
            continue

        sub["period"] = sub["date"].dt.to_period(freq_char)
        periods = []

        for period_ts, row in agg.iterrows():
            period_label    = period_ts.to_period(freq_char)
            period_articles = sub[sub["period"] == period_label]

            cols = ["date", "newspaper_name", "state", "sentiment", "raw_text"]
            top_pos = period_articles.nlargest(snippets_each, "sentiment")[cols]
            top_neg = period_articles.nsmallest(snippets_each, "sentiment")[cols]

            periods.append({
                "date":           str(period_ts.date()),
                "mean_sentiment": round(float(row["mean_sentiment"]), 4),
                "article_count":  int(row["article_count"]),
                "positive_pct":   round(float(row["positive_pct"]), 1),
                "negative_pct":   round(float(row["negative_pct"]), 1),
                "neutral_pct":    round(float(row["neutral_pct"]), 1),
                "top_positive":   _make_snippets(top_pos, snippet_len),
                "top_negative":   _make_snippets(top_neg, snippet_len),
            })

        output["figures"][fig] = {
            "periods":  periods,
            "by_state": _regional_sentiment(sub),
        }

    return output


def write_json(output: dict, out_dir: Path) -> None:
    path = out_dir / "sentiment_data.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    size_kb = path.stat().st_size / 1024
    print(f"  JSON exported -> {path}  ({size_kb:.0f} KB)")
