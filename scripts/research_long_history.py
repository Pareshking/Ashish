#!/usr/bin/env python3
"""Stage 12: the size-weighted book (F2) on 1996-2016, years it was not chosen on.

    python scripts/research_long_history.py run --data DIR --out OUT [--workers 4]
    python scripts/research_long_history.py report --data DIR --out OUT

DIR holds prices.parquet, membership_intervals.parquet and exit_gaps.csv of
github:Johnbrick123/sp500-data (public, no licence file: read locally, never
committed) and spy.csv (Date, Close: SPY with dividends, Yahoo). Every S&P 500
member is priced on every day, the dead ones from CRSP - but those have no volume,
so their size is unknown: F2 is run with a middling weight for them (F2, the
engine's rule) and with the largest one (F2W, the worst case).
docs/MOMENTUM_PREREG.md, "Stage 12". Research only.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import research_prereg as R  # noqa: E402

FIRST = pd.Period("1996-12", "M")              # the first signal; prices are read from 1994
BOOKS = ("L", "F2", "F2W")
COSTS = (10.0, 50.0)
PERIODS = {"1996-12 to 2006-11": ("1996-12-31", "2006-11-30"), "2006-12 to 2016-11 (asked)": ("2006-11-30", "2016-11-30"),
           "unseen: 1996-12 to 2011-02": ("1996-12-31", "2011-02-28"),
           "2016-12 to 2026-11, this data": ("2016-11-30", "2026-11-30"),
           "2011-03 to 2026-11, this data": ("2011-02-28", "2026-11-30")}
_D: dict = {}


def timeline(iv: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """membership.members_on's form, from [start, end) spans."""
    d0 = days[0]
    end = iv["end"].fillna(pd.Timestamp("2100-01-01"))
    base = sorted(set(iv.loc[(iv["start"] <= d0) & (end > d0), "ticker"]))
    moves: dict[pd.Timestamp, dict] = {}
    for col, key in (("start", "added"), ("end", "removed")):
        for r in iv[(iv[col] > d0)].itertuples():
            moves.setdefault(getattr(r, col), {"added": [], "removed": []})[key].append(r.ticker)
    return {"baseline": {"date": str(d0.date()), "symbols": base}, "aliases": {},
            "changes": [{"date": str(d.date()), **moves[d]} for d in sorted(moves)]}


def sectors(columns) -> dict[str, str]:
    """GICS label where our lists know the ticker, else a group of its own (not one big "Other")."""
    from src.engine.model_record import record_sector_map

    root_of = {c: re.sub(r"-(19|20)\d{4}$", "", c) for c in columns}
    known = record_sector_map(sorted(set(root_of.values())))
    # A dated ticker may be another company than today's owner: only undated ones are looked up.
    return {c: known.get(c, "Other") if root_of[c] == c and known.get(c, "Other") != "Other" else f"Unknown {c}"
            for c in columns}


def load(data: Path) -> dict:
    iv = pd.read_parquet(data / "membership_intervals.parquet")
    iv = iv[iv["end"].isna() | (iv["end"] > "1995-12-01")]
    p = pd.read_parquet(data / "prices.parquet", columns=["date", "ticker", "close", "adj_close", "volume"])
    p["date"] = pd.to_datetime(p["date"])
    p = p[(p["date"] >= "1994-01-01") & (p["date"] <= "2026-11-30") & p["ticker"].isin(iv["ticker"])]
    wide = {c: p.pivot(index="date", columns="ticker", values=c) for c in ("adj_close", "close", "volume")}
    close = wide["adj_close"]
    spy = pd.read_csv(data / "spy.csv", index_col=0, parse_dates=True)["Close"]
    close = close[close.index.isin(spy.index)]
    gaps = pd.read_csv(data / "exit_gaps.csv")
    size = R.traded_value(wide["close"], wide["volume"]).reindex(close.index)
    size = size.where(wide["volume"].reindex(close.index).gt(0).rolling(63, min_periods=1).sum() > 0)
    return {"close": close, "size": size, "spy": spy.reindex(close.index), "gaps": gaps,
            "membership": timeline(iv, close.index[close.index >= "1995-12-01"]), "sector_map": sectors(close.columns)}


def _init(data: str) -> None:
    _D.update(load(Path(data)))


def _one(name: str, offset: int, out: str) -> str:
    from src.engine.backtester import run_backtest

    close = _D["close"]
    start = close.index[int(R.signal_rows(close.index, offset)[FIRST]) + 1]
    months = (pd.Period("2026-11", "M") - pd.Period(start, "M")).n + 1
    for cost in COSTS:
        label = f"{name}_o{offset}_c{cost:.0f}"
        kw = R.base_kwargs(cost)
        if name == "L":
            kw.update(hold_cap=0.15, hold_cap_from=None, buy_size=0.05, weight_reset_months=(3, 9))
        else:
            size = _D["size"]
            if name == "F2W":
                size = size.T.fillna(2 * size.max(axis=1)).T
            kw.update(weight_method="Traded Value", _research_size=size, stock_cap=0.15)
        res = inspect.unwrap(run_backtest)(
            f"long-{label}", close, _benchmark_close=_D["spy"], sector_map=_D["sector_map"], _membership=_D["membership"],
            backtest_months=months, stateful_history=True, history_start=start, _actions=[], signal_offset=offset,
            research_label=f"long-{label}", **kw)
        res["equity_curve"].pct_change().iloc[1:].rename("net").to_frame().to_parquet(Path(out) / f"{label}.parquet")
        if cost == COSTS[0]:
            res["tradebook"].to_csv(Path(out) / f"{label}.trades.csv", index=False)
    return f"{name}_o{offset}"


def cmd_run(args) -> None:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.data,)) as pool:
        for f in [pool.submit(_one, n, o, args.out) for n in BOOKS for o in R.OFFSETS]:
            print(f.result(), flush=True)


def cmd_report(args) -> None:
    spy = pd.read_csv(Path(args.data) / "spy.csv", index_col=0, parse_dates=True)["Close"].pct_change()
    for cost in COSTS:
        runs = {(n, o): pd.read_parquet(Path(args.out) / f"{n}_o{o}_c{cost:.0f}.parquet")["net"] for n in BOOKS for o in R.OFFSETS}
        x = pd.concat({**runs, ("SPY", 0): spy}, axis=1, sort=True)
        for title, (a, b) in PERIODS.items():
            y = x[(x.index > a) & (x.index <= b)].dropna()
            A, col = y.to_numpy(), {k: i for i, k in enumerate(y.columns)}
            pick = {n: [col[(n, o)] for o in (R.OFFSETS if n != "SPY" else (0,))] for n in (*BOOKS, "SPY")}
            c, m = R._cagr(A), R._metrics(A, np.zeros(len(A)))
            rng, draws = np.random.default_rng(R.SEED), []
            for _ in range(R.N_DRAWS if cost == COSTS[0] else 0):
                d = R._cagr(A[R.block_indices(len(A), R.BLOCK, rng)])
                draws.append([d[pick[n]].mean() for n in pick])
            d = np.array(draws)
            print(f"\n{title}, {cost:.0f} bps ({y.index[0].date()} to {y.index[-1].date()})")
            for j, n in enumerate(pick):
                k = pick[n]
                line = f"  {n:4} {c[k].mean():7.2%} ({c[k].min():.1%} to {c[k].max():.1%})  max fall {m['mdd'][k].mean():.1%}"
                if len(d) and n.startswith("F2"):
                    line += (f"  ahead of L {(d[:, j] > d[:, 0]).mean():.0%} of draws, {int((c[k] > c[pick['L']]).sum())}/4 starts;"
                             f" of SPY {(d[:, j] > d[:, -1]).mean():.0%}, {int((c[k] > c[pick['SPY'][0]]).sum())}/4")
                print(line)
        if cost == COSTS[0]:
            yr = (1 + x).groupby(x.index.year).prod() - 1
            print((yr.T.groupby(level=0).mean() * 100).round(1).T.to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
