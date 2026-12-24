"""Build or carry forward data/all_time_highs.csv.

  python scripts/build_ath.py --full   # Yahoo's whole history (once, ~6 min)
  python scripts/build_ath.py          # nightly: the store's highs, and the file's from before the store
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.loaders import ath_loader  # noqa: E402
from src.loaders import price_store as ps  # noqa: E402


def from_store(long: pd.DataFrame | None = None) -> pd.DataFrame:
    long = ps.read_long() if long is None else long
    # Rows with no intraday high are skipped: the CRSP-derived rows of 25 former
    # members imported from github:Johnbrick123/sp500-data carry closes only, and
    # a symbol with no high at all made idxmax raise, which stopped every nightly
    # run from 11 Nov 2026 before its commit step.
    long = long[long["High"].notna()]
    i = long.groupby("Symbol", observed=True)["High"].idxmax()
    best = long.loc[i, ["Symbol", "High", "Date"]].rename(columns={"High": "ATH", "Date": "ATHDate"})
    best["AsOf"] = long["Date"].max()
    return best.reset_index(drop=True)


def from_yahoo_full(symbols: list[str]) -> pd.DataFrame:
    from scripts.sync_prices import CHUNK, _download

    rows = []
    for i in range(0, len(symbols), CHUNK):
        raw = _download(symbols[i:i + CHUNK], None)
        hi = raw["High"]
        for s in hi.columns:
            h = hi[s].dropna()
            if len(h):
                rows.append((s, float(h.max()), h.idxmax()))
        print(f"  {min(i + CHUNK, len(symbols))}/{len(symbols)}", flush=True)
    return pd.DataFrame(rows, columns=["Symbol", "ATH", "ATHDate"])


def combine(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([a[["Symbol", "ATH", "ATHDate"]], b[["Symbol", "ATH", "ATHDate"]]], ignore_index=True)
    both["ATHDate"] = pd.to_datetime(both["ATHDate"]).dt.tz_localize(None)
    both = both.sort_values(["Symbol", "ATH", "ATHDate"]).groupby("Symbol").tail(1)
    return both.reset_index(drop=True)


def carried(base: pd.DataFrame, first: pd.Series, actions: pd.DataFrame) -> pd.DataFrame:
    """The part of the committed file the store cannot answer: highs set before
    the symbol's first stored session, restated for splits since the file was
    written. A high inside the store comes from the store, which Yahoo restates
    on a split; carrying the old number kept SNDK at 2354.39 after its 8-for-1
    split of 20 Nov 2026, eight times its high."""
    b = base.copy()
    start = b["Symbol"].map(first)
    b = b[start.isna() | (pd.to_datetime(b["ATHDate"]) < start)]
    written = b.set_index("Symbol")["AsOf"].map(pd.Timestamp) if "AsOf" in b else pd.Series(dtype="datetime64[ns]")
    for sym, day, ratio in actions.loc[actions["Split"] > 0, ["Symbol", "Date", "Split"]].itertuples(index=False):
        if sym in written.index and day > written[sym]:
            b.loc[b["Symbol"] == sym, "ATH"] /= ratio
    return b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)
    long = ps.read_long()
    store = from_store(long)
    syms = sorted(pd.read_csv(os.path.join(ROOT, "data", "universe.csv"))["Yahoo"])
    base = from_yahoo_full(syms) if args.full else ath_loader.load_ath_snapshot()
    if not args.full and len(base):
        base = carried(base, long.groupby("Symbol", observed=True)["Date"].min(), ps.read_actions())
    out = combine(base, store) if len(base) else store
    out = out[out["Symbol"].isin(syms)].sort_values("Symbol")
    out["AsOf"] = pd.Timestamp(store["AsOf"].max()).date().isoformat()
    out["ATH"] = out["ATH"].round(4)
    out["ATHDate"] = pd.to_datetime(out["ATHDate"]).dt.strftime("%Y-%m-%d")
    out.to_csv(ath_loader.FILE, index=False)
    print(f"all-time highs: {len(out)} symbols as of {out['AsOf'].iloc[0]}; "
          f"{(pd.to_datetime(out['ATHDate']) < '2008-01-01').sum()} set before 2008")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
