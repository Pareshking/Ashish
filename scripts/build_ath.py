"""Build or carry forward data/all_time_highs.csv.

  python scripts/build_ath.py          # nightly: the store's highs, and the file's from before the store
  python scripts/build_ath.py --full   # ask Yahoo again for every high from before the store

An all-time high is the highest daily CLOSE (owner, 25 Dec 2026), split-adjusted
and not dividend-adjusted, with data/price_corrections.csv applied. It was the
highest intraday high before.

Yahoo is asked once for each symbol's high from before the store (PreStore, the
day it was asked): RIG, back in the list in Dec 2026, showed the store's own
high of May 2008 and not the higher one of Nov 2007. A row without the mark is
not carried. Corrected is the product of
the data/price_corrections.csv factors already in ATH.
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
    # An all-empty column makes idxmax raise, which stopped every nightly run from
    # 11 Nov 2026 before its commit step (the High of 25 former members, then).
    long = long[long["Close"].notna()]
    i = long.groupby("Symbol", observed=True)["Close"].idxmax()
    best = long.loc[i, ["Symbol", "Close", "Date"]].rename(columns={"Close": "ATH", "Date": "ATHDate"})
    best["AsOf"] = long["Date"].max()
    return best.reset_index(drop=True)


def from_yahoo_full(symbols: list[str], first: pd.Series) -> pd.DataFrame:
    """Each symbol's highest close from before its ``first`` stored session (ATH
    empty when there is none). Later highs are the store's: Yahoo's carry the
    events data/price_corrections.csv mends."""
    from scripts.sync_prices import CHUNK, _download

    rows = []
    for i in range(0, len(symbols), CHUNK):
        raw = _download(symbols[i:i + CHUNK], None)
        hi = raw["Close"]              # split-adjusted only: _download asks for auto_adjust=False
        hi.index = pd.to_datetime(hi.index).tz_localize(None)
        for s in hi.columns:
            h = hi[s].dropna()
            if len(h) < 2:
                continue            # not served, or one row (bought out): asked again
            h = h[h.index < first.get(s, pd.Timestamp.max)]
            rows.append((s, float(h.max()), h.idxmax()) if len(h) else (s, float("nan"), pd.NaT))
        print(f"  {min(i + CHUNK, len(symbols))}/{len(symbols)}", flush=True)
    return pd.DataFrame(rows, columns=["Symbol", "ATH", "ATHDate"])


def combine(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([a[["Symbol", "ATH", "ATHDate"]], b[["Symbol", "ATH", "ATHDate"]]], ignore_index=True)
    both["ATHDate"] = pd.to_datetime(both["ATHDate"]).dt.tz_localize(None)
    both = both.sort_values(["Symbol", "ATH", "ATHDate"]).groupby("Symbol").tail(1)
    return both.reset_index(drop=True)


def corrected(base: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Highs from before the store on the corrected basis its prices are read on
    (FHN's of 2004 ignored eight later stock dividends, about 13%).
    The factor in the number is kept beside it, so it is applied once."""
    b = base.copy()
    had = b["Corrected"].fillna(1.0) if "Corrected" in b else 1.0
    want = [float(events.loc[(events["Symbol"] == s) & (events["ExDate"] > pd.Timestamp(d)), "Factor"].prod())
            for s, d in zip(b["Symbol"], b["ATHDate"])]
    b["ATH"], b["Corrected"] = b["ATH"].astype(float) * want / had, want
    return b


def carried(base: pd.DataFrame, first: pd.Series, actions: pd.DataFrame,
            unapplied: frozenset = frozenset()) -> pd.DataFrame:
    """The part of the committed file the store cannot answer: highs set before
    the symbol's first stored session, restated for splits since the file was
    written. A high inside the store comes from the store, which Yahoo restates
    on a split; carrying the old number kept SNDK at 2354.39 after its 8-for-1
    split of 20 Nov 2026, eight times its high then. ``unapplied``: splits Yahoo
    recorded without adjusting its prices (scripts/sync_prices.py)."""
    b = base.copy()
    start = b["Symbol"].map(first)
    b = b[start.isna() | (pd.to_datetime(b["ATHDate"]) < start)]
    b["ATH"] = b["ATH"].astype(float)
    written = b.set_index("Symbol")["AsOf"].map(pd.Timestamp) if "AsOf" in b else pd.Series(dtype="datetime64[ns]")
    for sym, day, ratio in actions.loc[actions["Split"] > 0, ["Symbol", "Date", "Split"]].itertuples(index=False):
        if sym in written.index and day > written[sym] and (sym, day) not in unapplied:
            b.loc[b["Symbol"] == sym, "ATH"] /= ratio
    return b


def unapplied_splits() -> frozenset:
    from scripts.sync_prices import UNAPPLIED_FILE

    if not os.path.exists(UNAPPLIED_FILE):
        return frozenset()
    u = pd.read_csv(UNAPPLIED_FILE, parse_dates=["Date"], dtype={"Symbol": str})
    return frozenset(zip(u["Symbol"], u["Date"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args(argv)
    long = ps.read_long()
    store = from_store(long)
    syms = sorted(pd.read_csv(os.path.join(ROOT, "data", "universe.csv"))["Yahoo"])
    first = long.groupby("Symbol", observed=True)["Date"].min()
    base = ath_loader.load_ath_snapshot()
    asked = base.set_index("Symbol")["PreStore"].dropna() if "PreStore" in base else pd.Series(dtype=str)
    base = base[base["Symbol"].isin(asked.index)]
    if len(base):
        base = carried(base, first, ps.read_actions(), unapplied_splits())
    todo = syms if args.full else [s for s in syms if s not in asked.index]
    if todo:
        try:
            got = from_yahoo_full(todo, first)
            fresh = set(got["Symbol"])
            asked = pd.concat([asked[~asked.index.isin(fresh)],
                               pd.Series(str(store["AsOf"].max().date()), index=sorted(fresh), dtype=object)])
            got = got.dropna(subset=["ATH"])
            base = pd.concat([base[~base["Symbol"].isin(set(got["Symbol"]))], got], ignore_index=True)
        except Exception as exc:  # noqa: BLE001 - tried again tomorrow
            print(f"::warning::highs from before the store not asked for {len(todo)} symbols "
                  f"({type(exc).__name__}: {exc}); the file's stand", flush=True)
    events = ps.active_corrections()
    base = corrected(base, events)
    out = combine(base, store) if len(base) else store
    out = out[out["Symbol"].isin(syms)].sort_values("Symbol")
    out["AsOf"] = pd.Timestamp(store["AsOf"].max()).date().isoformat()
    out["Corrected"] = corrected(out[["Symbol", "ATH", "ATHDate"]], events)["Corrected"].round(6)
    out["PreStore"] = out["Symbol"].map(asked)
    out["ATH"] = out["ATH"].round(4)
    out["ATHDate"] = pd.to_datetime(out["ATHDate"]).dt.strftime("%Y-%m-%d")
    ps.write_text(out.to_csv(index=False), ath_loader.FILE)
    print(f"all-time highs: {len(out)} symbols as of {out['AsOf'].iloc[0]}; "
          f"{(pd.to_datetime(out['ATHDate']) < '2008-01-01').sum()} set before 2008")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
