#!/usr/bin/env python3
"""Stage 14: which part of the live rules costs return, on every S&P 500 member since 1972.

    python scripts/research_live_parts.py run --data DIR --out OUT [--workers 4] [--combine NAME ...]
    python scripts/research_live_parts.py report --out OUT --live STAGE13_OUT

One part of the live book is changed at a time, through the engine itself. DIR and
FRENCH_DIR as in research_half_century.py; STAGE13_OUT holds the unchanged book (live/)
and stage 13's runs. docs/MOMENTUM_PREREG.md, "Stage 14". Research only.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import logging
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import research_half_century as C  # noqa: E402
from scripts import research_long_history as H  # noqa: E402
from scripts import research_prereg as R  # noqa: E402

LIVE = dict(hold_cap=0.15, hold_cap_from=None, buy_size=0.05, weight_reset_months=(3, 9))
NO_EMA, NO_HIGH = {"ema_period": 1}, {"high_pct": 0.0001}
PARTS: dict[str, tuple[str, dict]] = {
    "noEMA": ("no 50-day average filter", NO_EMA),
    "noHigh": ("no 'within 20% of the 52-week high' filter", NO_HIGH),
    "noFilt": ("neither filter", {**NO_EMA, **NO_HIGH}),
    "buf20": ("no buffer: sold once out of the top 20", {"buffer_n": 20}),
    "buf80": ("wider buffer: sold once out of the top 80", {"buffer_n": 80}),
    "noSec": ("no sector limit", {"sector_cap": 1.0}),
    "ret": ("ranked on return, not return over volatility", {"score_method": "return"}),
    "mon": ("every holding back to 5% each month", {"hold_cap": None, "buy_size": None, "weight_reset_months": None}),
    "n50": ("50 stocks at 2%, sold once out of the top 100",
            {"top_n": 50, "buffer_n": 100, "stock_cap": 0.02, "buy_size": 0.02}),
    "no1m": ("one-month window dropped from the score", {"config_weights": (0.0, 0.30, 0.30, 0.20, 0.10)}),
    "w6": ("six-month window only", {"config_weights": (0.0, 0.0, 1.0, 0.0, 0.0)}),
    "w12": ("twelve-month window only", {"config_weights": (0.0, 0.0, 0.0, 0.0, 1.0)}),
}
COST = 10.0
HALVES = {"1972-1998": ("1971-12-31", "1998-12-31"), "1999-2026": ("1998-12-31", C.END), "whole": ("1971-12-31", C.END),
          "since Mar 2011": ("2011-02-28", C.END)}
_D: dict = {}


@contextlib.contextmanager
def filter_off(on: bool):
    """The engine buys above the average only, and has no switch for it: with a span of 1 the
    average is the price itself, so here it reads just under the price and every stock passes."""
    real = pd.DataFrame.ewm

    def ewm(self, *a, **k):
        if k.get("span") == 1:
            return types.SimpleNamespace(mean=lambda: self * 0.999)
        return real(self, *a, **k)

    if on:
        pd.DataFrame.ewm = ewm
    try:
        yield
    finally:
        pd.DataFrame.ewm = real


def run_one(name: str, change: dict, offset: int, out: str) -> str:
    from src.engine.backtester import run_backtest

    close = _D["close"]
    start = close.index[int(R.signal_rows(close.index, offset)[C.FIRST]) + 1]
    months = (pd.Period("2026-11", "M") - pd.Period(start, "M")).n + 1
    kw = {**R.base_kwargs(COST), **LIVE, **change}
    with filter_off(kw["ema_period"] == 1):
        res = inspect.unwrap(run_backtest)(
            f"part-{name}-{offset}", close, _benchmark_close=_D["spy"], sector_map=_D["sector_map"],
            _membership=_D["membership"], backtest_months=months, stateful_history=True, history_start=start, _actions=[],
            signal_offset=offset, research_label=f"part-{name}-{offset}", **kw)
    res["equity_curve"].pct_change().iloc[1:].rename("net").to_frame().to_parquet(Path(out) / f"{name}_o{offset}.parquet")
    res["monthly"][["Period Start", "Period End", "Turnover %", "Holdings"]].to_parquet(
        Path(out) / f"{name}_o{offset}.monthly.parquet")
    return f"{name}_o{offset}"


def cmd_run(args) -> None:
    inp, iv, _fr = C.load(Path(args.data))
    close = inp["close"]
    _D.update({"close": close, "spy": inp["spy"], "sector_map": H.sectors(close.columns),
               "membership": H.timeline(iv, close.index[close.index >= "1970-01-02"])})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    books = {"L": {}, **{n: c for n, (_t, c) in PARTS.items()}}
    if args.combine:                            # several parts at once, named by the plan's rule
        books = {"+".join(args.combine): {k: v for n in args.combine for k, v in PARTS[n][1].items()}}
    todo = [(n, c, o) for n, c in books.items() for o in R.OFFSETS if not (out / f"{n}_o{o}.monthly.parquet").exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for f in [pool.submit(run_one, n, c, o, str(out)) for n, c, o in todo]:
            print(f.result(), flush=True)


def at_cost(net: pd.Series, monthly: pd.DataFrame, extra_bps: float) -> pd.Series:
    """The book at a higher cost: the extra on each rebalance's turnover, on its first session after the fill."""
    out = net.copy()
    k = np.minimum(out.index.searchsorted(pd.to_datetime(monthly["Period Start"]), side="right"), len(out) - 1)
    np.subtract.at(arr := out.to_numpy(copy=True), k, monthly["Turnover %"].to_numpy() / 100 * extra_bps / 1e4)
    return pd.Series(arr, out.index)


def cmd_report(args) -> None:
    out, s13 = Path(args.out), Path(args.live)
    fr = R._french()
    rf = fr["ff3_d"]["RF"]
    names = sorted({p.name.split("_o")[0] for p in out.glob("*.monthly.parquet")})
    X = {c: {} for c in C.COSTS}
    turn = {}
    for n in names:
        for o in R.OFFSETS:
            net, m = pd.read_parquet(out / f"{n}_o{o}.parquet")["net"], pd.read_parquet(out / f"{n}_o{o}.monthly.parquet")
            turn.setdefault(n, []).append(m["Turnover %"].sum() / 100 / (len(net) / 252))
            X[10.0][n, o], X[50.0][n, o] = net, at_cost(net, m, 40.0)
    for o in R.OFFSETS:                          # the same book, run twice: once at 10 bps, once at 50
        a, b = pd.read_parquet(s13 / "live" / f"L_o{o}_c10.parquet")["net"], pd.read_parquet(s13 / "live" / f"L_o{o}_c50.parquet")["net"]
        yearly = [float((1 + z).prod() ** (252 / len(z)) - 1) for z in (a, X[10.0]["L", o], b, X[50.0]["L", o])]
        print(f"check L_o{o}: 10 bps stage 13 {yearly[0]:.4%}, here {yearly[1]:.4%}; 50 bps run {yearly[2]:.4%}, from turnover {yearly[3]:.4%}")
        for n in ("J6", "N20"):
            for c in C.COSTS:
                X[c][n, o] = pd.read_parquet(s13 / "runs" / f"{R.run_label(n, o, c)}.parquet")["net"]
        for c in C.COSTS:
            X[c]["MKT", o] = fr["ff3_d"]["Mkt-RF"] + rf
    X = {c: pd.concat(x, axis=1, sort=True).loc[:C.END].dropna() for c, x in X.items()}
    for title, (a, b) in HALVES.items():
        x, y = (X[c][(X[c].index > pd.Timestamp(a)) & (X[c].index <= pd.Timestamp(b))] for c in C.COSTS)
        s, boot = C.stats(x, rf, R.N_DRAWS)
        s["at50"] = C.stats(y, rf)[0]["cagr"]
        cg = pd.DataFrame(R._metrics(x.to_numpy(), np.zeros(len(x))), index=x.columns)["cagr"].unstack()
        s["starts_L"], s["p_L"] = (cg.sub(cg.loc["L"], axis=1) > R.EPS).sum(axis=1), boot.gt(boot["L"], axis=0).mean()
        s["gap"], s["turnover"] = s["cagr"] - s.loc["L", "cagr"], pd.Series({n: np.mean(t) for n, t in turn.items()})
        s[["cagr", "lo", "hi", "mdd", "at50", "gap", "turnover"]] *= 100
        print(f"\n== {title}: {x.index[0].date()} to {x.index[-1].date()}\n{s.sort_values('cagr', ascending=False).round(2).to_string()}")
        if title == "1972-1998":
            p = s.loc[[n for n in PARTS if n in s.index]]
            print("passes the first half:", list(p.index[(p["p_L"] >= 0.9) & (p["starts_L"] == 4) & (p["at50"] > s.loc["L", "at50"])]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("run", "report"))
    p.add_argument("--data")
    p.add_argument("--out", required=True)
    p.add_argument("--live")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--combine", nargs="+", choices=list(PARTS))
    args = p.parse_args()
    logging.disable(logging.WARNING)
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
