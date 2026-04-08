"""
split_parquet.py
================
Splits AmericanStories_Master.parquet into smaller files, each covering
a ~5-year window, and writes them into a subfolder called
AmericanStories_Chunks/.

The date boundaries are chosen to align with meaningful historical
periods rather than arbitrary calendar math, so the chunks land on
years that are easy to reason about (e.g. 1787-1791, 1792-1796, ...).
You can customise the chunk boundaries or switch to automatic equal-
sized splits -- both options are documented in the Configuration block.

Output files are named like:
    AmericanStories_1787_1791.parquet
    AmericanStories_1792_1796.parquet
    ...

Run:
    python split_parquet.py
"""

import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")


# -- Helper -------------------------------------------------------------------

def split_parquet(
    src_path,
    out_dir,
    boundaries,
    chunk_years,
    prefix,
):
    """
    Load the parquet file, parse dates, and write one output file per
    time window.

    Parameters
    ----------
    src_path    : path to the source parquet file
    out_dir     : directory to write chunks into (created if missing)
    boundaries  : explicit list of year start-points, e.g. [1787, 1792, 1797].
                  The last value is treated as the exclusive upper bound.
                  Set to None to auto-generate from chunk_years instead.
    chunk_years : used only when boundaries is None; number of years per chunk
    prefix      : filename prefix for output files
    """
    print(f"Loading {src_path} ...")
    df = pd.read_parquet(src_path)
    print(f"  {len(df):,} rows  x  {len(df.columns)} columns")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce", infer_datetime_format=True)
    n_bad = df["date"].isna().sum()
    if n_bad:
        print(f"  (!) {n_bad:,} rows with unparseable dates dropped")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    year_min = int(df["date"].dt.year.min())
    year_max = int(df["date"].dt.year.max())
    print(f"  Date range: {year_min} -> {year_max}")

    # Build window list: list of (start_inclusive, end_exclusive) year pairs
    if boundaries is not None:
        windows = list(zip(boundaries[:-1], boundaries[1:]))
    else:
        starts = list(range(year_min, year_max + 1, chunk_years))
        windows = [(s, s + chunk_years) for s in starts]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {out_dir.resolve()}")
    print(f"Writing {len(windows)} chunks...\n")

    total_written = 0
    for start_yr, end_yr in windows:
        mask = (df["date"].dt.year >= start_yr) & (df["date"].dt.year < end_yr)
        chunk = df[mask].reset_index(drop=True)

        if chunk.empty:
            print(f"  {start_yr}-{end_yr - 1}  -- no data, skipping")
            continue

        fname = out_dir / f"{prefix}_{start_yr}_{end_yr - 1}.parquet"
        chunk.to_parquet(fname, index=False)
        size_mb = fname.stat().st_size / 1_048_576
        print(
            f"  {start_yr}-{end_yr - 1}"
            f"  {len(chunk):>8,} rows"
            f"  {size_mb:6.1f} MB"
            f"  ->  {fname.name}"
        )
        total_written += len(chunk)

    print(f"\nOK  {total_written:,} total rows written across {len(windows)} files")
    if total_written != len(df):
        missed = len(df) - total_written
        print(f"(!) {missed:,} rows fell outside all defined windows -- check boundaries")


# -- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    HERE = Path(__file__).parent

    # ---- Configuration -------------------------------------------------------

    # Source file (must be in the same directory as this script)
    SRC_FILE = HERE / "AmericanStories_Master.parquet"

    # Output folder (created automatically inside the same directory)
    OUT_DIR  = HERE / "AmericanStories_Chunks"

    # Filename prefix for each chunk
    PREFIX   = "AmericanStories"

    # ---- Chunk boundaries ----------------------------------------------------
    # Option A (default): explicit year boundaries aligned to historical periods.
    #   Each entry is the START of a chunk; the last entry is the exclusive end.
    #   Change these to whatever date ranges make sense for your analysis.
    #
    # Option B: set BOUNDARIES = None and set CHUNK_YEARS to split evenly
    #   by a fixed number of years instead (e.g. every 5 years from the
    #   earliest date in the dataset).

    BOUNDARIES = [
        1780,   # chunk covers 1780-1784  (Confederation era)
        1785,   # chunk covers 1785-1789  (Constitutional Convention & ratification)
        1790,   # chunk covers 1790-1794  (Washington first/second terms)
        1795,   # chunk covers 1795-1799  (Adams administration, XYZ Affair)
        1800,   # chunk covers 1800-1804  (Jefferson first term, Louisiana Purchase)
        1805,   # chunk covers 1805-1809  (Jefferson second term, Embargo Act)
        1810,   # chunk covers 1810-1814  (War of 1812, Tecumseh)
        1815,   # chunk covers 1815-1819  (Era of Good Feelings, Barbary Wars end)
        1820,   # chunk covers 1820-1824  (Missouri Compromise, Monroe Doctrine)
        1825,   # chunk covers 1825-1829  (J.Q. Adams, Tariff of Abominations)
        1830,   # chunk covers 1830-1834  (Jackson bank war, Indian Removal)
        1835,   # chunk covers 1835-1839  (Panic of 1837, Van Buren)
        1840,   # chunk covers 1840-1844  (Harrison/Tyler, early Polk era)
        1845,   # exclusive upper bound -- extend this if your data goes further
    ]

    # Only used when BOUNDARIES = None
    CHUNK_YEARS = 5

    # ---- Run -----------------------------------------------------------------

    split_parquet(
        src_path    = SRC_FILE,
        out_dir     = OUT_DIR,
        boundaries  = BOUNDARIES,
        chunk_years = CHUNK_YEARS,
        prefix      = PREFIX,
    )
