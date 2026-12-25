"""Cross-check stored closes against Nasdaq.com's official closes.

Nasdaq.com serves each stock's official close (the primary listing exchange's
closing print, split-adjusted) for about ten years, one request per symbol,
for NYSE- as well as Nasdaq-listed stocks. It is an independent source for the
CLOSE: it does not share Yahoo's pipeline.

  python scripts/audit_nasdaq.py --sample 150          # random sample
  python scripts/audit_nasdaq.py --symbols AAPL MSFT   # named symbols

Writes ``reports/nasdaq_audit_<date>.csv`` (one row per symbol) and prints a
summary. Exit 1 when the share of compared closes within TOLERANCE falls below
PASS_SHARE, or when Nasdaq.com answered for fewer than MIN_SERVED of the
current members asked (silence is not agreement), so a scheduled run alerts.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.core import market_time as mt  # noqa: E402
from src.loaders import nasdaq  # noqa: E402
from src.loaders import price_store as ps  # noqa: E402

TOLERANCE = 0.005        # 0.5% of the close
PASS_SHARE = 0.995       # of all compared (symbol, date) pairs
MIN_SERVED = 0.8         # of the symbols asked
DELAY_S = 0.5


def nasdaq_history(sym: str, start: str, end: str) -> pd.Series:
    """Official closes from ``start``. The API returns no rows at all when
    ``end`` is in the past (probed 10 Nov 2026), so ``end`` should be today."""
    rows = nasdaq.history(sym, start, end)
    return rows.set_index("Date")["Close"].rename(sym) if len(rows) else pd.Series(dtype=float)


EXCEPTIONS = os.path.join(ROOT, "data", "nasdaq_exceptions.csv")
RECENT = 400   # sessions: what the 12-month ranking and the 6-month backtest read


def exceptions() -> dict[str, pd.Timestamp]:
    """Reviewed adjustment differences: closes before ``Before`` are reported
    apart, with their reason, and do not count against the pass mark."""
    if not os.path.exists(EXCEPTIONS):
        return {}
    e = pd.read_csv(EXCEPTIONS, dtype=str)
    return {s: pd.Timestamp(b) for s, b in zip(e["Symbol"], e["Before"])}


def compare(stored: pd.Series, official: pd.Series, before: pd.Timestamp | None = None,
            recent_from: pd.Timestamp | None = None, former: bool = False) -> dict:
    """``recent_from``: the first session of the window the site reads. A former
    member's own last 400 rows are not that window.

    ``former``: put the two series on one share basis at their last common
    session first. A former member is no longer refreshed, so a split after it
    left is in Nasdaq.com's history and not in ours (RC, exactly 10 times on
    every session, Dec 2026); its returns, which are what is read, are the same.
    An event inside the history, or another company, still disagrees."""
    excluded = 0
    if before is not None:
        excluded = int((stored.index < before).sum())
        stored = stored[stored.index >= before]
    j = pd.concat([stored.rename("ours"), official.rename("nasdaq")], axis=1, join="inner").dropna()
    if j.empty:
        return {"compared": 0, "within": 0, "worst_date": "", "worst_pct": float("nan"), "ours_only": len(stored), "nasdaq_only": len(official)}
    if former:
        j["nasdaq"] *= j["ours"].iloc[-1] / j["nasdaq"].iloc[-1]
    d = (j["ours"] / j["nasdaq"] - 1).abs()
    w = d.idxmax()
    rec = d.iloc[-RECENT:] if recent_from is None else d[d.index >= recent_from]
    return {
        "excluded": excluded,
        "recent_compared": int(len(rec)),
        "recent_within": int((rec <= TOLERANCE).sum()),
        "recent_worst_pct": round(float(rec.max()) * 100, 3) if len(rec) else 0.0,
        "compared": int(len(j)),
        "within": int((d <= TOLERANCE).sum()),
        "worst_date": str(w.date()),
        "worst_pct": round(float(d.loc[w]) * 100, 3),
        "ours_only": int(len(stored.index.difference(official.index))),
        "nasdaq_only": int(len(official.index.difference(stored.index))),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", type=int, default=150)
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--seed", type=int, default=None, help="default: today's date, so a daily run rotates")
    ap.add_argument("--all", action="store_true", help="every symbol in the store (about 90 minutes)")
    ap.add_argument("--from", dest="since", default=None, help="compare from this date (default: ten years)")
    args = ap.parse_args(argv)

    today = mt.ny_today()
    start = args.since or str((pd.Timestamp(today) - pd.DateOffset(years=10)).date())
    long = ps.read_long(start=start)
    # A former member is compared only while anything reads its rows: later ones
    # are often another company under a reused ticker (WOLF, PARA, SPWR: Nov 2026).
    from scripts.audit_prices import within_membership

    long = within_membership(long)
    close = ps.wide(long, "Close")
    recent_from = close.index[-RECENT] if len(close) > RECENT else close.index.min()
    syms = args.symbols or sorted(close.columns)
    if not args.symbols and not args.all:
        random.Random(args.seed if args.seed is not None else int(today.strftime("%Y%m%d"))).shuffle(syms)
        syms = syms[: args.sample]

    ex = exceptions()
    current = set(pd.read_csv(os.path.join(ROOT, "data", "universe.csv"))["Yahoo"])
    rows = []
    # A checkpoint, so a long --all run that is stopped resumes where it was.
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    ckpt = os.path.join(ROOT, "reports", f"nasdaq_audit_{today}{'_all' if args.all else ''}.partial.csv")
    if os.path.exists(ckpt):
        done = pd.read_csv(ckpt)
        rows = done.to_dict("records")
        syms = [x for x in syms if x not in set(done["symbol"])]
        print(f"  resuming: {len(rows)} done, {len(syms)} to go", flush=True)
    for i, sym in enumerate(syms):
        try:
            off = nasdaq_history(sym, start, str(today))
            res = compare(close[sym].dropna() if sym in close else pd.Series(dtype=float), off, ex.get(sym), recent_from, sym not in current)
            res["error"] = "" if len(off) else "no rows"
        except Exception as exc:  # noqa: BLE001
            res = {"compared": 0, "within": 0, "error": f"{type(exc).__name__}"}
        res["symbol"] = sym
        rows.append(res)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(syms)}", flush=True)
            pd.DataFrame(rows).to_csv(ckpt, index=False)
        time.sleep(DELAY_S)

    rep = pd.DataFrame(rows).set_index("symbol")
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    out = os.path.join(ROOT, "reports", f"nasdaq_audit_{today}{'_all' if args.all else ''}.csv")
    rep.to_csv(out)
    n, w = int(rep["compared"].sum()), int(rep["within"].sum())
    share = w / n if n else 0.0
    for c in ("recent_compared", "recent_within"):
        if c not in rep:
            rep[c] = 0
    rep[["recent_compared", "recent_within"]] = rep[["recent_compared", "recent_within"]].fillna(0)
    rn, rw = int(rep["recent_compared"].sum()), int(rep["recent_within"].sum())
    rshare = rw / rn if rn else 0.0
    for c in ("worst_pct", "recent_worst_pct"):
        if c not in rep:            # not one symbol answered
            rep[c] = float("nan")
    rep["error"] = rep["error"].fillna("")       # read back from a checkpoint
    bad = rep[(rep["compared"] > 0) & (rep["within"] < rep["compared"])].sort_values("worst_pct", ascending=False)
    print(f"Nasdaq cross-check {today}: {len(rep)} symbols, {n:,} closes compared, "
          f"{share:.4%} within {TOLERANCE:.1%}; {int((rep['error'] != '').sum())} symbols not served")
    if "excluded" in rep and rep["excluded"].fillna(0).sum():
        exc = rep[rep["excluded"].fillna(0) > 0]
        print("reviewed exceptions (data/nasdaq_exceptions.csv), closes left out: "
              + ", ".join(f"{i} {int(v)}" for i, v in exc["excluded"].items()))
    print(f"last {RECENT} sessions: {rn:,} closes compared, {rshare:.4%} within {TOLERANCE:.1%}")
    rbad = rep[rep["recent_within"] < rep["recent_compared"]].sort_values("recent_worst_pct", ascending=False)
    if len(rbad):
        print("recent disagreements:")
        print(rbad[["recent_compared", "recent_within", "recent_worst_pct"]].to_string())
    if len(bad):
        print("symbols with closes outside tolerance (worst first):")
        print(bad.head(30).to_string())
    print(f"report: {out}")
    # Counted on today's members: Nasdaq.com drops a bought-out company's history, so
    # a sample that drew many of them failed though 105 of 106 members were served
    # and every recent close agreed (25 Dec 2026).
    asked = rep[rep.index.isin(current)] if rep.index.isin(current).any() else rep
    served = int((asked["compared"] > 0).sum())
    gone = int(((rep["compared"] == 0) & ~rep.index.isin(current)).sum())
    if gone:
        print(f"{gone} former member(s) no longer served by Nasdaq.com, not checked")
    if served < MIN_SERVED * len(asked):
        print(f"::error::Nasdaq.com answered for {served} of {len(asked)} symbols: too few to judge by")
        return 1
    # The pass mark applies to the window the site reads; the full ten years
    # are reported (spin-offs Yahoo never adjusted sit there).
    return 0 if rshare >= PASS_SHARE else 1


if __name__ == "__main__":
    raise SystemExit(main())
