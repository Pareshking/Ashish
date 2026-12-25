"""S&P index levels for size leadership: S&P 500 (large), 400 (mid), 600 (small),
against the S&P 1500 benchmark, all from data/benchmarks.csv (Yahoo's ^GSPC,
^SP400, ^SP600 price indices and SPTM, the S&P 1500 ETF).

``fetch_index_levels`` returns Paresh's long shape (date, index, close);
``benchmarks`` the wide daily frame with columns sp500, sp400, sp600, sp1500
(SPTM price), sp1500_total (SPTM dividend-adjusted) and bench_tr, the benchmark:
the S&P 500 with dividends (SPY's adjusted close).
"""

from __future__ import annotations

import pandas as pd

from src.core.logger import logger
from src.loaders import benchmark_store

COLUMNS = {"^GSPC": "sp500", "^SP400": "sp400", "^SP600": "sp600", "SPTM": "sp1500", "SPTM_TR": "sp1500_total",
           "SPY_TR": "bench_tr", "IJH_TR": "sp400_total", "IJR_TR": "sp600_total"}
SIZE_KEYS = ("sp500", "sp400", "sp600")
# The same three with dividends: the funds SPY, IJH and IJR (owner, 25 Dec 2026:
# every size comparison and trend vote carries dividends, as the book does).
TOTAL_KEYS = {"bench_tr": "sp500", "sp400_total": "sp400", "sp600_total": "sp600"}


def benchmarks() -> pd.DataFrame | None:
    # No st.cache_data: benchmark_store.read() already keeps the parsed file
    # until the file changes. An hour's cache here showed yesterday's index
    # closes beside today's prices.
    try:
        df = benchmark_store.read()
    except Exception as exc:  # noqa: BLE001
        logger.warning("benchmarks.csv unreadable: %s", type(exc).__name__)
        return None
    if df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return None
    return df.rename(columns=COLUMNS)[[c for c in COLUMNS.values() if c in df.rename(columns=COLUMNS)]]


def fetch_index_levels() -> pd.DataFrame | None:
    b = benchmarks()
    if b is None:
        return None
    keys = [k for k in SIZE_KEYS if k in b]
    long = b[keys].reset_index().melt(id_vars="Date", var_name="index", value_name="close")
    return long.rename(columns={"Date": "date"}).dropna()


def fetch_total_levels() -> pd.DataFrame | None:
    """The three sizes with dividends, under the same keys as the price indices."""
    b = benchmarks()
    if b is None or not set(TOTAL_KEYS) <= set(b.columns):
        return None
    wide = b[list(TOTAL_KEYS)].rename(columns=TOTAL_KEYS)
    long = wide.reset_index().melt(id_vars="Date", var_name="index", value_name="close")
    return long.rename(columns={"Date": "date"}).dropna()


# Paresh's name, kept for the ported pages.
nse_benchmarks = benchmarks
