"""Stocks that stopped trading: when, and for what cash (data/delistings.csv).

A stock bought for cash has no more closes, but it is not a gap in the data: the
holder has the cash. Yahoo does not say so. It drops the ticker, sometimes after
a few invented rows (AES, Dec 2026: two rows repeating the last session's
volume), and the index list can keep the name for days. This file states the
event, with its evidence, and ``apply`` puts it into the closes on the way out
of the store: nothing after the last trade, the cash on the closing session, and
no price from then on. The engine carries a position at its last price, so it is
held at the cash paid.

  LastTrade     the last session it traded
  Closed        the session the holder was paid from (blank: none known)
  CashPerShare  what was paid (blank: delisted without cash terms known, so a
                position stays at its last trade)

No row yet is safe: the position is carried at the last stored price, the pages
say its prices stopped, and scripts/check_held_stocks.py asks for the row.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DELISTINGS_FILE = Path(__file__).resolve().parents[2] / "data" / "delistings.csv"
COLUMNS = ["Symbol", "LastTrade", "Closed", "CashPerShare", "Reason", "Evidence", "Checked"]


@lru_cache(maxsize=4)
def _read(path: str, _stamp: tuple) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"Symbol": str})
    missing = [c for c in COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    d["LastTrade"] = pd.to_datetime(d["LastTrade"])
    d["Closed"] = pd.to_datetime(d["Closed"]).fillna(d["LastTrade"])
    d["CashPerShare"] = pd.to_numeric(d["CashPerShare"])
    bad = d[d["LastTrade"].isna() | (d["Closed"] < d["LastTrade"]) | (d["CashPerShare"] <= 0)
            | d["Evidence"].fillna("").str.strip().eq("") | d["Symbol"].duplicated()]
    if len(bad):
        raise ValueError(f"{path}: check the row(s) for {', '.join(bad['Symbol'].astype(str))}")
    return d


def read(path: Path | str | None = None) -> pd.DataFrame:
    """The rows, one per symbol; empty when there is no file."""
    p = Path(path or DELISTINGS_FILE)
    try:
        s = p.stat()
    except FileNotFoundError:
        return pd.DataFrame(columns=COLUMNS)
    return _read(str(p), (s.st_mtime_ns, s.st_size)).copy()


def closed_by(day, path: Path | str | None = None) -> set[str]:
    """Symbols that had stopped trading by ``day``."""
    d = read(path)
    return set() if d.empty else set(d.loc[d["Closed"] <= pd.Timestamp(day), "Symbol"])


def terms(symbol: str, as_of=None, path: Path | str | None = None) -> dict | None:
    """The row for ``symbol`` if it had closed by ``as_of``, else None."""
    d = read(path)
    if d.empty:
        return None
    hit = d[d["Symbol"] == symbol]
    if hit.empty or (as_of is not None and hit["Closed"].iloc[0] > pd.Timestamp(as_of)):
        return None
    return hit.iloc[0].to_dict()


def apply(close: pd.DataFrame, path: Path | str | None = None) -> pd.DataFrame:
    """``close`` (unadjusted for dividends, Date x Symbol) with each event in it."""
    d = read(path)
    d = d[d["Symbol"].isin(close.columns)]
    if d.empty or close.empty:
        return close
    out = close.copy(deep=False)
    for r in d.itertuples():
        col = out[r.Symbol].where(out.index <= r.LastTrade)
        paid = out.index[out.index >= r.Closed]
        if pd.notna(r.CashPerShare) and len(paid) and col.notna().any():
            col.loc[paid[0]] = r.CashPerShare
        out[r.Symbol] = col
    return out


def recent_leavers(history: dict | None, day, days: int = 45, path: Path | str | None = None) -> list[str]:
    """Symbols dropped from ``history``'s list in the ``days`` before ``day`` that
    may still trade. A held stock that leaves the index is sold only at the next
    rebalance, up to five weeks on, so its closes are needed until then."""
    from src.engine.membership import members_on

    day = pd.Timestamp(day)
    since = day - pd.Timedelta(days=days)
    left = {s for c in (history or {}).get("changes") or [] if since <= pd.Timestamp(c["date"]) <= day
            for s in c.get("removed") or []}
    back = members_on(history, day.date()) if left else set()
    return sorted(left - (back or set()) - closed_by(day, path))
