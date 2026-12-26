"""S&P 500 book with stacked filters (owner, 10 Nov 2026: "S&P 500 with more
filters"). Combinations FIXED BEFORE ANY RESULT, from the sources' recipes:

  C1  Gray & Vogel: drop the worse half of the qualified by FIP
  C2  C1 + no new buys while the S&P 500 is below its 10-month SMA (Faber)
  C3  C2 + the stock's GICS sector in the stronger half by 12-month return
         + the stock's own 12-month return above the 4% risk-free rate
  C4  C1 + same-month history (Heston & Sadka) not in the lowest fifth of the
         members + the market gate of C2 (26 Dec 2026, TODO B20)

Each against the S&P 500 book with no extra filter, Jan 2020 - last completed
month, point-in-time S&P 500 members (data/membership_monthly.csv), the live
record's configuration otherwise. Reported: a year, max drawdown, Sharpe,
both halves, a paired 63-session block bootstrap (2,000 draws), the months with
fewer than 20 names, and a yearly walk-forward from 2022.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.research_filters import live_kwargs, RISK_FREE, walk_forward  # noqa: E402
from src.engine import filters, membership as mem  # noqa: E402
from src.engine.backtester import run_backtest  # noqa: E402
from src.engine.model_record import record_sector_map  # noqa: E402
from src.loaders import benchmark_store as bs, nse_long  # noqa: E402


def sp500_history() -> dict:
    pm = pd.read_csv(os.path.join(ROOT, "data", "membership_monthly.csv"), parse_dates=["Date"])
    al = json.load(open(os.path.join(ROOT, "data", "membership_history.json")))["aliases"]
    h = mem.empty_history("S&P 500")
    for d, g in pm[pm["Index"] == "S&P 500"].groupby("Date"):
        h, _ = mem.record_snapshot(h, d.date(), g["Yahoo"])
    h["aliases"] = al
    return h


def run(name, close, h, bench, extra):
    months = (pd.Period(pd.Timestamp.today(), freq="M") - pd.Period("2020-01", freq="M")).n
    r = run_backtest(f"combo_{name}", close, **live_kwargs(), sector_map=record_sector_map(close.columns),
                     _benchmark_close=bench, backtest_months=months, _membership=h, stateful_history=True,
                     history_start=pd.Timestamp("2020-01-01"), research_label=(f"combo_{name}" if extra else None), **extra)
    eq = pd.Series(r["equity_curve"]).dropna()
    names = pd.DataFrame(r["monthly"])["Holdings"].astype(float)
    return eq.pct_change().dropna(), names


def stats(d: pd.Series) -> dict:
    eq = (1 + d).cumprod()
    yrs = len(d) / 252
    a = eq.iloc[-1] ** (1 / yrs) - 1
    ex = d - RISK_FREE / 252
    return {"a_year": a * 100, "max_dd": (eq / eq.cummax() - 1).min() * 100,
            "sharpe": ex.mean() / d.std() * np.sqrt(252)}


def main() -> int:
    whole = nse_long.load()[0].astype("float64")
    close = whole.loc["2018-06-01":]
    h = sp500_history()
    ever = set(h["baseline"]["symbols"]).union(*[set(c["added"]) for c in h["changes"]])
    ever |= {h["aliases"][s]["new_symbol"] for s in ever if s in h["aliases"]}
    close = close[[c for c in close.columns if c in ever]]
    bench = bs.history("max", "SPTM_TR")
    spx = bs.history("max", "^GSPC")
    fip = -filters.frog_in_the_pan(close, 252, 21)
    market = filters.faber_trend(spx, 10, close.index)
    sector = filters.industry_momentum(close, record_sector_map(close.columns)).attrs["rank"] > 0.5
    own = filters.period_return(close, 252) > RISK_FREE
    mkt_frame = pd.DataFrame(np.repeat(market.reindex(close.index).fillna(True).to_numpy()[:, None], close.shape[1], 1),
                             index=close.index, columns=close.columns)
    # The month before the coming one's history, as a share of the index's members then.
    season = filters.same_month_seasonality(whole[close.columns], 10, 5).reindex(close.index).ffill()
    member = pd.DataFrame({d: close.columns.isin(mem.members_on(h, d, canonical=True) or []) for d in close.index}, index=close.columns).T
    s_ok = ~(season.where(member).rank(axis=1, pct=True) <= 0.2)
    combos = {
        "base": {},
        "C1": dict(_research_values=fip, research_drop=0.5, research_gate_on="buy"),
        "C2": dict(_research_values=fip, research_drop=0.5, _research_gate=market, research_gate_on="buy"),
        "C3": dict(_research_values=fip, research_drop=0.5,
                   _research_gate=(mkt_frame & sector.reindex_like(close).fillna(False) & own.fillna(False)),
                   research_gate_on="buy"),
        "C4": dict(_research_values=fip, research_drop=0.5, _research_gate=(mkt_frame & s_ok), research_gate_on="buy"),
    }
    runs = {k: run(k, close, h, bench, v) for k, v in combos.items()}
    rets = {k: v[0] for k, v in runs.items()}
    df = pd.DataFrame(rets).dropna()
    b = bench.reindex(df.index).pct_change().fillna(0)
    rows = []
    rng = np.random.default_rng(0)
    n, blk = len(df), 63
    for k in df:
        s = stats(df[k])
        h1, h2 = df.iloc[: n // 2], df.iloc[n // 2:]
        d1 = stats(h1[k])["a_year"] - stats(h1["base"])["a_year"]
        d2 = stats(h2[k])["a_year"] - stats(h2["base"])["a_year"]
        draws = []
        for _ in range(2000 if k != "base" else 0):
            idx = np.concatenate([np.arange(st, min(st + blk, n)) for st in rng.integers(0, n - blk, n // blk + 1)])[:n]
            draws.append(stats(df[k].iloc[idx])["a_year"] - stats(df["base"].iloc[idx])["a_year"])
        lo, hi = (np.percentile(draws, [5, 95]) if draws else (np.nan, np.nan))
        rows.append((k, s["a_year"], s["max_dd"], s["sharpe"], s["a_year"] - stats(df["base"])["a_year"], d1, d2, lo, hi,
                     np.mean(np.array(draws) > 0) * 100 if draws else np.nan))
    out = pd.DataFrame(rows, columns=["variant", "a_year", "max_dd", "sharpe", "vs_base", "H1", "H2", "p5", "p95", "ahead_pct"])
    sb = stats(b)
    print(f"{df.index[0].date()}..{df.index[-1].date()}, point-in-time S&P 500; S&P 1500 TR {sb['a_year']:.1f}% a year, "
          f"max DD {sb['max_dd']:.1f}%")
    print(out.round(2).to_string(index=False))
    print("months under 20 names: " + ", ".join(f"{k} {int((v[1] < 20).sum())} of {len(v[1])} (fewest {v[1].min():.0f})"
                                                for k, v in runs.items()))
    wf = walk_forward(df.rename(columns={"base": "live"}), [k for k in df if k != "base"], 2022)
    b0 = df["base"].reindex(wf.index)
    print(f"walk-forward from 2022: {stats(wf)['a_year'] - stats(b0)['a_year']:+.2f} points a year; picks {wf.attrs['picks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
