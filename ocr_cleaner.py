"""
ocr_cleaner.py
==============
Lightweight OCR post-correction for early 19th-century newspaper text.

Strategy:
  1. Fix known systematic OCR substitutions (long-s/f, rn->m, etc.)
  2. Remove tokens that look like pure OCR garbage (mostly non-alpha, very short, etc.)
  3. Optionally run a period-aware spell correction using a custom vocabulary

This module is imported by historical_sentiment_analysis.py and build_json.py
if CLEAN_OCR = True is set in their __main__ blocks.

It can also be run standalone to preview corrections:
    python ocr_cleaner.py --sample "fome obfcure phrafe from 1800s newf"
"""

import re
import unicodedata
from functools import lru_cache

# ── Systematic character-level OCR substitutions ─────────────────────────────
# Long s (ſ) was commonly used before ~1810; OCR often reads it as f
# Other common 19th-century OCR errors are listed here.

CHAR_SUBS = [
    # Long-s variants
    (r'\bſ',      's'),     # leading long-s
    (r'ſ\b',      's'),     # trailing long-s
    ('ſ',         's'),     # mid-word long-s
    # Common letter confusions
    ('rn',        'm'),     # rn misread as m is actually fine; m->rn is the OCR error
    # We fix m that should be rn contextually via the word corrector below
    # Ligature artifacts
    ('æ',         'ae'),
    ('œ',         'oe'),
    ('fi',        'fi'),    # fi ligature
    ('fl',        'fl'),    # fl ligature
    # Unicode noise
    ('\u00ad',    ''),      # soft hyphen
    ('\u200b',    ''),      # zero-width space
]

# ── Regex patterns for garbage token removal ──────────────────────────────────

# Token is garbage if it:
#   - is all digits with length > 6 (page numbers etc. are ok, long number strings are noise)
#   - contains more than 2 consecutive identical characters (OCR smear)
#   - is shorter than 2 chars and not a letter or digit
#   - contains 3+ non-alpha chars in a row

GARBAGE_RE = re.compile(
    r'^\d{7,}$'                   # long digit strings
    r'|(.)\1{2,}'                 # 3+ repeated same char
    r'|^[^a-zA-Z0-9]{2,}$'       # all punctuation/symbols
    r'|[^a-zA-Z0-9\s\'\-]{3,}',  # 3+ consecutive non-alpha
)

# ── Common OCR word-level corrections (period-appropriate) ───────────────────
# Maps bad OCR output -> correct word. Only single-token corrections.
# Sourced from common patterns in early American newspaper OCR.

WORD_SUBS: dict[str, str] = {
    # Long-s word forms
    "faid":       "said",
    "fay":        "say",
    "fays":       "says",
    "fhall":      "shall",
    "fhould":     "should",
    "fuch":       "such",
    "fome":       "some",
    "foon":       "soon",
    "ftate":      "state",
    "ftates":     "states",
    "ftill":      "still",
    "fince":      "since",
    "firft":      "first",
    "ftrong":     "strong",
    "fupport":    "support",
    "fubject":    "subject",
    "fervice":    "service",
    "foldier":    "soldier",
    "fenate":     "senate",
    "feek":       "seek",
    "feem":       "seem",
    "feems":      "seems",
    "feen":       "seen",
    "felf":       "self",
    "fent":       "sent",
    "fide":       "side",
    "fign":       "sign",
    "fir":        "sir",
    "fland":      "stand",
    "fpeak":      "speak",
    "fpirit":     "spirit",
    "ftar":       "star",
    "ftep":       "step",
    "ftrike":     "strike",
    "furvey":     "survey",
    "fwear":      "swear",
    "obfcure":    "obscure",
    "newf":       "news",
    "phrafe":     "phrase",
    "prefident":  "president",
    "congrefs":   "congress",
    "addrefs":    "address",
    "occafion":   "occasion",
    "meafure":    "measure",
    "pleafure":   "pleasure",
    "treafury":   "treasury",
    "treafon":    "treason",
    "expenfes":   "expenses",
    "diftinguifhed": "distinguished",
    "illuftrious": "illustrious",
    # Common rn/m confusions (m where rn expected)
    "govement":   "government",
    "govenment":  "government",
    "admistration": "administration",
    # Hyphenation artifacts (words split across lines)
    # These appear as tokens ending in - and are handled by join logic below
    # Number/letter OCR confusion
    "l":          "I",    # lowercase L read as capital I (only standalone)
    "0":          "O",    # zero read as O (only standalone in word context — handled below)
    # Archaic spellings that VADER misses (map to modern form for scoring only)
    "publick":    "public",
    "republick":  "republic",
    "democratick": "democratic",
    "federalift":  "federalist",
    "monarchift":  "monarchist",
    "whigg":       "whig",
    "tory":        "tory",
}

# ── Hyphenation re-joiner ─────────────────────────────────────────────────────
# Lines ending in a hyphen split a word across a column; rejoin them.

HYPHEN_RE = re.compile(r'(\w+)-\s*\n\s*(\w+)')


def _normalize_unicode(text: str) -> str:
    """Decompose and re-encode to strip unexpected Unicode variants."""
    return unicodedata.normalize("NFKC", text)


def _apply_char_subs(text: str) -> str:
    for old, new in CHAR_SUBS:
        text = text.replace(old, new)
    return text


def _rejoin_hyphens(text: str) -> str:
    return HYPHEN_RE.sub(r'\1\2', text)


@lru_cache(maxsize=50_000)
def _correct_word(token: str) -> str:
    """Apply word-level correction to a single token (case-insensitive lookup)."""
    lower = token.lower()
    if lower in WORD_SUBS:
        # Preserve original capitalisation pattern
        corrected = WORD_SUBS[lower]
        if token[0].isupper() and len(corrected) > 0:
            return corrected[0].upper() + corrected[1:]
        return corrected
    return token


def _clean_token(token: str) -> str:
    """Return empty string if token looks like OCR garbage, else return token."""
    if GARBAGE_RE.search(token):
        return ""
    return token


def clean_text(text: str, aggressive: bool = False) -> str:
    """
    Main entry point. Apply all cleaning steps to a single article's text.

    Parameters
    ----------
    text      : raw OCR text
    aggressive: if True, also remove tokens flagged as garbage (may remove
                legitimate archaic words — use with caution for sentiment scoring)
    """
    if not text or not isinstance(text, str):
        return ""

    text = _normalize_unicode(text)
    text = _apply_char_subs(text)
    text = _rejoin_hyphens(text)

    # Word-level pass
    tokens = text.split()
    cleaned = []
    for tok in tokens:
        # Strip surrounding punctuation for lookup, preserve it in output
        stripped = tok.strip(".,;:!?\"'()[]{}—-")
        corrected = _correct_word(stripped)
        # Re-attach surrounding punctuation
        if stripped and corrected != stripped:
            tok = tok.replace(stripped, corrected, 1)

        if aggressive:
            tok = _clean_token(tok)

        if tok:
            cleaned.append(tok)

    return " ".join(cleaned)


# ── Batch cleaner for DataFrames ──────────────────────────────────────────────

def clean_dataframe_column(series, aggressive: bool = False):
    """Apply clean_text to every row of a pandas Series. Returns a new Series."""
    return series.fillna("").apply(lambda t: clean_text(t, aggressive=aggressive))


# ── CLI preview ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Preview OCR cleaning on sample text")
    p.add_argument("--sample", type=str, help="Text string to clean")
    p.add_argument("--aggressive", action="store_true")
    args = p.parse_args()

    sample = args.sample or (
        "The Prefident faid that the ftate of the Union was ftrong, "
        "and that the Senrate fhould fupport the meafures of the admiftration."
    )
    print("ORIGINAL:")
    print(sample)
    print("\nCLEANED:")
    print(clean_text(sample, aggressive=args.aggressive))
