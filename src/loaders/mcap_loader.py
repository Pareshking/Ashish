"""Market caps in dollars, from data/market_caps.csv (scripts/sync_market_caps.py)."""

from __future__ import annotations

import os
from typing import Sequence

import pandas as pd

from src.core.config import REPO_MCAP_FILE


def fetch_market_caps(symbols: Sequence[str], force_refresh: bool = False) -> pd.Series:
    if not os.path.exists(REPO_MCAP_FILE):
        return pd.Series(dtype=float)
    df = pd.read_csv(REPO_MCAP_FILE, dtype={"Symbol": str})
    s = pd.Series(pd.to_numeric(df["MarketCap"], errors="coerce").values, index=df["Symbol"])
    return s.reindex(list(symbols))


def with_market_caps(rank_df: pd.DataFrame, market_caps: pd.Series) -> pd.DataFrame:
    """``rank_df`` with "Market Cap ($B)" read from ``market_caps`` (dollars).

    Shown, never scored, so no rank moves. A symbol the caps do not have keeps
    the table's value."""
    column = "Market Cap ($B)"
    if column not in rank_df.columns or "Symbol" not in rank_df.columns or market_caps is None or market_caps.empty:
        return rank_df
    caps = pd.to_numeric(rank_df["Symbol"].map(market_caps.to_dict()), errors="coerce") / 1e9
    return rank_df.assign(**{column: caps.fillna(rank_df[column])})
