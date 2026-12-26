#!/usr/bin/env python3
"""Stage 13: published momentum strategies on every S&P 500 member since 1972.

    python scripts/research_half_century.py run --data DIR --out OUT [--workers 4]
    python scripts/research_half_century.py live --data DIR --out OUT [--workers 2]
    python scripts/research_half_century.py report --data DIR --out OUT

DIR: prices.parquet and membership_intervals.parquet of github:Johnbrick123/sp500-data
(public, no licence file: read locally, never committed). FRENCH_DIR: Ken French's
factor files. The dead companies have no volume, so nothing here is weighted by size.
docs/MOMENTUM_PREREG.md, "Stage 13". Research only.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import research_long_history as H  # noqa: E402
from scripts import research_prereg as R  # noqa: E402
from scripts import research_published as P  # noqa: E402

FIRST = pd.Period("1971-12", "M")
END = pd.Timestamp("2026-10-30")               # the last day of French's file
COSTS = (10.0, 50.0)
# Spin-offs and one special dividend the source books as a loss: that day's return is set to zero.
NOT_LOSSES = (("COMS-201004", "2000-07-28"), ("NSI-200306", "2001-12-03"), ("CNXT-201104", "2002-06-26"),
              ("ACV-201105", "2006-11-17"))
NEW = {
    "J6": ("6-month momentum, top tenth, six-month hold (Jegadeesh & Titman's 6/6)", None, 6),
    "RAM": ("12-1 return / volatility, 100 names, twice a year (S&P 500 Momentum, equal weight)", (2, 8), 1),
    "MSC": ("6- and 12-month return / volatility, 100 names, twice a year (MSCI Momentum, equal weight)", (5, 11), 1),
    "BSC": ("JT scaled to 12% volatility, rest in T-bills (after Barroso & Santa-Clara)", None, 1),
    "FT": ("JT while the market is above its 200-day average, else T-bills (Faber's filter)", None, 1),
    "HS": ("Best average return in the same calendar month, top tenth (Heston & Sadka)", None, 1),
    "N20": ("12-1 momentum, 20 names, equal weight", None, 1),
}
KEPT = ("JT", "GH", "NM", "RM", "QM", "CL", "CF", "LV", "TF", "MAD", "TSM", "DM", "FL", "JTM")
STRATEGIES = {**{k: P.STRATEGIES[k] for k in KEPT}, **NEW}
EW = {"EW": ("Every member, equal weight, monthly", None, 1)}
PERIODS = {"whole": ("1971-12-31", END), "unseen, 1972 to Feb 2011": ("1971-12-31", "2011-02-28"),
           "Mar 2011 to Oct 2026": ("2011-02-28", END), "first half, 1972-1998": ("1971-12-31", "1998-12-31"),
           "second half, 1999-2026": ("1998-12-31", END), "last 20 years, Nov 2006 on": ("2006-10-31", END)}


class Signals(P.Signals):
    member: np.ndarray

    def members(self, i):
        return self.member[i] & np.isfinite(self.px[i])

    def EW(self, i, held):
        return self.equal(np.flatnonzero(self.members(i)))

    def NM(self, i, held):                      # equal weight here: no sizes
        return self.equal(self.best(self.change(i, P.YEAR, 126), self.members(i) & self.enough(i, P.YEAR), 0.20))

    def J6(self, i, held):
        return self.equal(self.best(self.change(i, 131, 5), self.members(i) & self.enough(i, 131), 0.10))

    def RAM(self, i, held):
        v = np.nanstd(self.ret[i - P.YEAR + 1: i - P.MONTH + 1], axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = self.change(i, P.YEAR, P.MONTH) / v
        return self.equal(self.best(s, self.members(i) & self.enough(i, P.YEAR), n=100))

    def MSC(self, i, held):
        v = self.vol(i, 756)
        ok = self.members(i) & self.enough(i, P.YEAR + P.MONTH) & (v > 0)
        z = np.zeros(len(self.cols))
        for look in (126, P.YEAR):
            with np.errstate(invalid="ignore", divide="ignore"):
                s = (self.change(i, look + P.MONTH, P.MONTH) - self.bills(i, look)) / v
            z = z + np.clip((s - s[ok].mean()) / s[ok].std(), -3, 3)
        return self.equal(self.best(z, ok, n=100))

    def BSC(self, i, held):
        pick = self._jt(i)
        v = np.nan_to_num(self.ret[i - 125: i + 1][:, pick]).mean(axis=1).std(ddof=1) * P.YEAR ** 0.5
        return self.equal(pick) * min(1.0, 0.12 / v)

    def FT(self, i, held):
        up = self.spy[i] >= self.spy[i - 199: i + 1].mean()
        return self.JT(i, held) if up else np.zeros(len(self.cols))

    def HS(self, i, held):
        m = pd.Period(self.idx[i], "M") + 1
        last = self.month_ret
        r = np.array([last[m - 12 * k] for k in range(1, 11) if m - 12 * k in last])
        n = np.isfinite(r).sum(axis=0)
        s = np.where(n >= 3, np.nansum(r, axis=0) / np.maximum(n, 1), np.nan)
        return self.equal(self.best(s, self.members(i), 0.10))

    def N20(self, i, held):
        return self.equal(self.best(self.change(i, P.YEAR, P.MONTH), self.members(i) & self.enough(i, P.YEAR), n=20))


def month_returns(px: np.ndarray, idx: pd.DatetimeIndex) -> dict[pd.Period, np.ndarray]:
    rows = R.month_last_rows(idx)
    return {m: px[int(rows[m])] / px[int(rows[m - 1])] - 1 for m in rows.index[1:]}


def member_table(iv: pd.DataFrame, idx: pd.DatetimeIndex, cols: pd.Index) -> np.ndarray:
    out, at = np.zeros((len(idx), len(cols)), bool), {c: k for k, c in enumerate(cols)}
    for r in iv.itertuples():
        if r.ticker in at:
            a = idx.searchsorted(r.start)
            b = len(idx) if pd.isna(r.end) else idx.searchsorted(r.end)
            out[a:b, at[r.ticker]] = True
    return out


def load(data: Path) -> tuple[dict, pd.DataFrame, dict]:
    fr = R._french()
    iv = pd.read_parquet(data / "membership_intervals.parquet")
    p = pd.read_parquet(data / "prices.parquet", columns=["date", "ticker", "adj_close"])
    p["date"] = pd.to_datetime(p["date"])
    p = p[(p["date"] <= END) & p["ticker"].isin(iv["ticker"])]
    close = p.pivot(index="date", columns="ticker", values="adj_close").sort_index().astype(float)
    market = (1 + fr["ff3_d"]["Mkt-RF"] + fr["ff3_d"]["RF"])
    close = close[close.index.isin(market.index)]
    for t, d in NOT_LOSSES:
        k = close.index.get_loc(pd.Timestamp(d))
        col = close[t].to_numpy(copy=True)
        col[:k] *= col[k] / col[k - 1]
        close[t] = col
    spy = market.reindex(close.index).cumprod()
    inp = {"close": close, "split_close": close.iloc[:, :1], "volume": close.iloc[:, :1], "spy": spy, "sector_map": {},
           "membership": None, "m0": FIRST, "end_month": pd.Period(END, "M"), "end_date": close.index[-1]}
    return inp, iv, fr


def _set_costs() -> None:
    R.COSTS = COSTS
    P.CASH_EARNS_BILLS |= {"BSC", "FT"}


def cmd_run(args) -> None:
    _set_costs()
    inp, iv, fr = load(Path(args.data))
    R._INP = inp
    # Built once here and shared with the workers (fork): the tables are large.
    s0 = Signals({**inp, "split_close": inp["close"], "volume": inp["close"]}, fr, 0)
    s0.size = None
    s0.member = member_table(iv, s0.idx, s0.cols)
    s0.month_ret = month_returns(s0.px, s0.idx)
    s0._res = R.residual_scores(s0.close, fr["ff3_m"])
    for o in R.OFFSETS:
        s = copy.copy(s0)
        s.offset, s.rows, s._betas = o, R.signal_rows(s0.idx, o), {}
        P._S[o] = s
    P.run_all({**EW, **STRATEGIES}, Path(args.out), args.workers, None, init=None, initargs=())


def cmd_live(args) -> None:
    """The live rules, through the engine itself."""
    inp, iv, _fr = load(Path(args.data))
    close = inp["close"]
    H.FIRST = FIRST
    H._D.update({"close": close, "size": None, "spy": inp["spy"], "sector_map": H.sectors(close.columns),
                 "membership": H.timeline(iv, close.index[close.index >= "1970-01-02"])})
    out = Path(args.out) / "live"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for f in [pool.submit(H._one, "L", o, str(out)) for o in R.OFFSETS]:
            print(f.result(), flush=True)


# ── report ───────────────────────────────────────────────────────────────────

def table(out: Path, cost: float, market: pd.Series) -> pd.DataFrame:
    x = {(n, o): pd.read_parquet(out / "runs" / f"{R.run_label(n, o, cost)}.parquet")["net"]
         for n in (*EW, *STRATEGIES) for o in R.OFFSETS}
    x.update({("L", o): pd.read_parquet(out / "live" / f"L_o{o}_c{cost:.0f}.parquet")["net"] for o in R.OFFSETS})
    x.update({("MKT", o): market for o in R.OFFSETS})
    return pd.concat(x, axis=1, sort=True).loc[:END].dropna()


def stats(x: pd.DataFrame, rf: pd.Series, draws: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per book the mean over start dates; and each draw's yearly return (block bootstrap)."""
    a = x.to_numpy()
    m = R._metrics(a, rf.reindex(x.index).ffill().to_numpy())
    t = pd.DataFrame(m, index=x.columns)
    s = t.groupby(level=0).mean()
    s["lo"], s["hi"] = t["cagr"].groupby(level=0).min(), t["cagr"].groupby(level=0).max()
    rng, lr = np.random.default_rng(R.SEED), np.log1p(a)
    b = [np.expm1(np.bincount(R.block_indices(len(a), R.BLOCK, rng), minlength=len(a)) @ lr * P.YEAR / len(a))
         for _ in range(draws)]
    boot = pd.DataFrame(b, columns=x.columns).T.groupby(level=0).mean().T if draws else pd.DataFrame()
    return s, boot


def cmd_report(args) -> None:
    _set_costs()
    fr, out = R._french(), Path(args.out)
    rf = fr["ff3_d"]["RF"]
    market = fr["ff3_d"]["Mkt-RF"] + rf
    X = {c: table(out, c, market) for c in COSTS}
    ours, res = list(STRATEGIES), {}
    for title, (a, b) in PERIODS.items():
        for c in COSTS:
            x = X[c][(X[c].index > pd.Timestamp(a)) & (X[c].index <= pd.Timestamp(b))]
            s, boot = stats(x, rf, R.N_DRAWS if c == COSTS[0] else 0)
            cg = pd.DataFrame(R._metrics(x.to_numpy(), np.zeros(len(x))), index=x.columns)["cagr"].unstack()
            for vs in ("MKT", "EW", "L"):
                s[f"starts_{vs}"] = (cg.sub(cg.loc[vs], axis=1) > R.EPS).sum(axis=1)
                if len(boot):
                    s[f"p_{vs}"] = boot.gt(boot[vs], axis=0).mean()
            res[title, c] = s
            if title == "whole" and len(boot):
                for vs in ("MKT", "EW", "L"):
                    g = s["cagr"] - s["cagr"][vs]
                    star = boot[ours].sub(boot[vs], axis=0) - g[ours]
                    print(f"best of {len(ours)} against {vs}: {g[ours].idxmax()} {g[ours].max():+.2%}, luck p = "
                          f"{(star.max(axis=1) >= g[ours].max()).mean():.2f}")
            if c == COSTS[0]:
                f = s.sort_values("cagr", ascending=False).copy()
                f["at50"] = np.nan
                print(f"\n== {title}: {x.index[0].date()} to {x.index[-1].date()}")
                f[["cagr", "lo", "hi", "mdd"]] *= 100
                print(f.drop(columns="at50").round(2).to_string())
            else:
                print("at 50 bps:", (s["cagr"] * 100).round(1).sort_values(ascending=False).to_dict())
    un, new, all10, all50 = (res[k] for k in (("unseen, 1972 to Feb 2011", 10.0), ("Mar 2011 to Oct 2026", 10.0),
                                              ("whole", 10.0), ("whole", 50.0)))
    print("\n== verdicts")
    for n in [*ours, "L"]:
        why = [f"{vs}: {t}" for vs in ("MKT", "EW") for t, bad in (
            ("unseen draws", un.loc[n, f"p_{vs}"] < 0.9), ("unseen starts", un.loc[n, f"starts_{vs}"] < 4),
            ("since 2011", new.loc[n, "cagr"] <= new.loc[vs, "cagr"]), ("50 bps", all50.loc[n, "cagr"] <= all50.loc[vs, "cagr"])) if bad]
        better = [t for t, bad in (
            ("1972-2011", un.loc[n, "cagr"] <= un.loc["L", "cagr"]), ("since 2011", new.loc[n, "cagr"] <= new.loc["L", "cagr"]),
            ("draws", all10.loc[n, "p_L"] < 0.9), ("starts", all10.loc[n, "starts_L"] < 4),
            ("50 bps", all50.loc[n, "cagr"] <= all50.loc["L", "cagr"]),
            ("fall", all10.loc[n, "mdd"] < all10.loc["L", "mdd"] - 0.05)) if bad] if n != "L" else ["is L"]
        print(f"{n:4} works: {'YES' if not why else 'no - ' + ', '.join(why)} | better than L: {'YES' if not better else 'no - ' + ', '.join(better)}")
    h1, h2 = res["first half, 1972-1998", 10.0].loc[ours], res["second half, 1999-2026", 10.0]
    for m in ("cagr", "sharpe"):
        top = h1[m].nlargest(3).index
        print(f"best three of 1972-1998 by {m}: {list(top)}; later {h2.loc[top, 'cagr'].round(4).to_dict()}, "
              f"market {h2.loc['MKT', 'cagr']:.2%}, L {h2.loc['L', 'cagr']:.2%}; rank correlation {h1[m].rank().corr(h2.loc[ours, m].rank()):.2f}")
    dec = X[10.0].T.groupby(level=0).mean().T
    d = (1 + dec).groupby(dec.index.year // 10 * 10).apply(lambda q: q.prod() ** (P.YEAR / len(q)) - 1)
    print("\nby decade (mean of the four start dates)\n", (d.T * 100).round(1).to_string())
    json.dump({f"{k[0]}|{k[1]:.0f}": v.to_dict("index") for k, v in res.items()}, open(out / "results.json", "w"), indent=1, default=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("run", "live", "report"))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    {"run": cmd_run, "live": cmd_live, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
