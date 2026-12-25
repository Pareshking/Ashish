"""All-time highs, from ``data/all_time_highs.csv`` (scripts/build_ath.py).

An all-time high is the highest split-adjusted daily close (owner, 25 Dec 2026),
not the highest intraday price. The price store starts in 2008; a stock's
all-time high can be older (banks in 2007, technology in 2000), so Yahoo is asked
once for the highest close from before it; nightly, the store's highs replace every one it
covers and only those from before it are carried, restated for splits, so it is
a true all-time high for every member Yahoo has full history for. Columns:
Symbol, ATH, ATHDate, AsOf, Corrected and PreStore (see the script).
"""

from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FILE = os.path.join(ROOT, "data", "all_time_highs.csv")
_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}


def clear_snapshot_cache() -> None:
    _CACHE.clear()


def load_ath_snapshot(path: str | None = None) -> pd.DataFrame:
    p = path or FILE
    if not os.path.exists(p):
        return pd.DataFrame(columns=["Symbol", "ATH", "ATHDate", "AsOf"])
    m = os.path.getmtime(p)
    hit = _CACHE.get(p)
    if hit and hit[0] == m:
        return hit[1]
    df = pd.read_csv(p, dtype={"Symbol": str})
    _CACHE[p] = (m, df)
    return df


def ath_series(path: str | None = None) -> pd.Series:
    df = load_ath_snapshot(path)
    return pd.Series(pd.to_numeric(df["ATH"], errors="coerce").values, index=df["Symbol"], dtype=float)


def ath_date_series(path: str | None = None) -> pd.Series:
    df = load_ath_snapshot(path)
    return pd.Series(pd.to_datetime(df["ATHDate"], errors="coerce").values, index=df["Symbol"])
