#!/usr/bin/env python3
"""Stage 11: published value, quality and earnings strategies on the point-in-time
S&P 500, long only (docs/MOMENTUM_PREREG.md, "Stage 11").

    python scripts/sync_fundamentals.py fetch --cache DIR && python scripts/sync_fundamentals.py build --cache DIR
    python scripts/research_fundamental.py data --cache DIR          # coverage and market values, no returns
    python scripts/research_fundamental.py run --cache DIR --out OUT [--workers 4]
    python scripts/research_fundamental.py check --out OUT           # against real ETFs (Yahoo)
    python scripts/research_fundamental.py report --out OUT --runs ENGINE_DIR

Research only: nothing here touches the live book.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import research_prereg as R  # noqa: E402
from scripts import research_published as P  # noqa: E402
from scripts.fundamental_panel import Panel, events  # noqa: E402
from scripts.research_spmo import cap_weights  # noqa: E402

CIKS = ROOT / "data" / "member_ciks.csv"
START = pd.Period("2012-02", "M")              # the first signal: SUE needs three years of quarters
YEARLY, HALF_YEAR = 12, 6                      # tranches: one renewed a month, each held that long
SPECIAL = 0.10                                 # a dividend above this share of the price is a one-off

STRATEGIES: dict[str, tuple[str, tuple[int, ...] | None, int]] = {
    "EY": ("Earnings yield, top fifth, held a year (Basu)", None, YEARLY),
    "BM": ("Book-to-market, top 30%, size-weighted, held a year (Fama & French)", None, YEARLY),
    "AM": ("Acquirer's Multiple: 30 cheapest by EBIT / enterprise value (Carlisle)", None, YEARLY),
    "MF": ("Magic Formula: 30 best by EBIT / EV and return on capital (Greenblatt)", None, YEARLY),
    "TV": ("Trending Value: cheapest tenth of six ratios, 25 best six-month winners (O'Shaughnessy)", None, YEARLY),
    "VM": ("Value and momentum, half each, top third, size-weighted (Asness, Moskowitz & Pedersen)", None, 1),
    "PY": ("Net payout yield, top fifth, held a year (Boudoukh et al.)", None, YEARLY),
    "CP": ("Conservative Formula with its payout leg (Blitz & van Vliet)", P.QUARTERLY, 1),
    "GP": ("Gross profitability, top 30%, size-weighted, held a year (Novy-Marx)", None, YEARLY),
    "GV": ("Gross profitability and value, top 30%, size-weighted, held a year (Novy-Marx)", None, YEARLY),
    "FS": ("Piotroski F-score 8 or 9 in the cheapest fifth, held a year", None, YEARLY),
    "AG": ("Lowest asset growth, a tenth, held a year (Cooper, Gulen & Schill)", None, YEARLY),
    "AC": ("Lowest accruals, a tenth, held a year (Sloan)", None, YEARLY),
    "SU": ("Earnings surprise, top tenth, held six months (Bernard & Thomas)", None, HALF_YEAR),
    "SM": ("Earnings surprise and six-month return, top tenth, held six months (Chan, Jegadeesh & Lakonishok)",
           None, HALF_YEAR),
    "QX": ("S&P 500 Quality index method: 100 names, size x score", P.HALF_YEARLY, 1),
    "EX": ("S&P 500 Enhanced Value index method: 100 names, size x score", P.HALF_YEARLY, 1),
}


def ratio(a, b) -> np.ndarray:
    """a / b where b is above zero, else missing."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def ranks(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """0 (lowest) to 1 (highest) among ``ok``; missing where there is no figure."""
    r = pd.Series(np.where(ok, x, np.nan)).rank()
    n = r.notna().sum()
    return ((r - 1) / max(n - 1, 1)).to_numpy()


def zscore(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """S&P's: winsorised at the 2.5th and 97.5th percentiles, standardised, held to +/-4."""
    v = np.where(ok, x, np.nan)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    v = np.clip(v, lo, hi)
    return np.clip((v - np.nanmean(v)) / np.nanstd(v), -4, 4)


def f_score(k: pd.DataFrame, gp: np.ndarray, gp_1y: np.ndarray) -> np.ndarray:
    """Piotroski's nine points; a point whose figures are missing is not given."""
    roa, roa1 = ratio(k["ni"], k["assets"]), ratio(k["ni_1y"], k["assets_1y"])
    pts = [k["ni"] > 0, k["cfo"] > 0, roa > roa1, k["cfo"] > k["ni"],
           ratio(k["ltd"].fillna(0), k["assets"]) <= ratio(k["ltd_1y"].fillna(0), k["assets_1y"]),
           ratio(k["ca"], k["cl"]) > ratio(k["ca_1y"], k["cl_1y"]),
           k["shares"] <= k["shares_1y"],
           ratio(gp, k["rev"]) > ratio(gp_1y, k["rev_1y"]),
           ratio(k["rev"], k["assets"]) > ratio(k["rev_1y"], k["assets_1y"])]
    return np.sum([np.asarray(p, bool) for p in pts], axis=0).astype(float)


def dividends_paid(split_close: pd.DataFrame, actions: pd.DataFrame) -> np.ndarray:
    """Ordinary dividends a share over the last 252 sessions, from the price store."""
    from src.loaders.price_store import spin_dividends

    a = actions[(actions["Dividend"] > 0) & ~spin_dividends(actions) & actions["Symbol"].isin(split_close.columns)]
    row = split_close.index.searchsorted(a["Date"])
    ok = (row > 0) & (row < len(split_close))
    a, row = a[ok], row[ok]
    col = split_close.columns.get_indexer(a["Symbol"])
    before = split_close.ffill().to_numpy(float)[row - 1, col]
    keep = a["Dividend"].to_numpy() <= SPECIAL * before
    d = np.zeros(split_close.shape)
    np.add.at(d, (row[keep], col[keep]), a["Dividend"].to_numpy()[keep])
    c = np.cumsum(d, axis=0)
    return c - np.vstack([np.zeros((P.YEAR, d.shape[1])), c[:-P.YEAR]])


class Fundamentals(P.Signals):
    """Target weights at a signal row, from prices up to it and filings before it."""

    def __init__(self, inp: dict, fr: dict, offset: int, fund: pd.DataFrame, floats: pd.DataFrame):
        from src.loaders import price_store as ps

        super().__init__(inp, fr, offset)
        acts = ps.read_actions()
        # A name that has left the market has no dividend rows: what it paid is read from its cash flows.
        self.no_rows = ~self.cols.isin(acts["Symbol"])
        self.panel = Panel(fund, floats, inp["split_close"], events(acts, ps.active_corrections()),
                           pd.read_csv(CIKS).groupby("Symbol")["CIK"].max(), self.no_rows)
        self.paid = dividends_paid(inp["split_close"], acts)
        self.split_px = inp["split_close"].ffill(limit=5).to_numpy(float)
        self.fin = self.sector == "Financials"
        self.fin_util = self.fin | (self.sector == "Utilities")
        self._figs: dict[int, dict] = {}

    def figures(self, i: int) -> dict[str, np.ndarray]:
        if i not in self._figs:
            k = self.panel.at(i)
            num = {c: k[c].to_numpy(float) for c in k.columns if c not in ("filed", "period")}
            z = {c: np.nan_to_num(v) for c, v in num.items()}
            f = dict(num)
            f["k"] = k
            f["be"] = num["equity"] - z["pref"]
            f["be_1y"] = num["equity_1y"] - z["pref_1y"]
            f["ebit"] = np.where(np.isfinite(num["opinc"]), num["opinc"], num["pretax"] + z["interest"])
            f["ebitda"] = f["ebit"] + z["da"]
            for y in ("", "_1y"):
                f["debt" + y] = z["ltd" + y] + z["std" + y]
                f["noa" + y] = f["be" + y] + f["debt" + y] - z["cash" + y]
                f["gross" + y] = np.where(np.isfinite(num["gp" + y]), num["gp" + y], num["rev" + y] - num["cogs" + y])
            f["ev"] = num["cap"] + f["debt"] + z["pref"] + z["minority"] - z["cash"]
            f["capital"] = np.maximum(num["ca"] - z["cash"] - (num["cl"] - z["std"]), 0) + num["ppe"]
            f["bm"], f["ep"], f["sp"] = (ratio(f[a], num["cap"]) for a in ("be", "ni", "rev"))
            bought = np.where(np.isfinite(num["cap"]), z["buyback"] - z["issue"], np.nan)
            paid = np.where(self.no_rows, ratio(z["div"], num["cap"]), ratio(self.paid[i], self.split_px[i]))
            f["payout"] = paid + ratio(bought, num["cap"])
            f["gpa"] = ratio(f["gross"], num["assets"])
            f["sue"] = ratio(num["dni"], num["dni_sd"])
            self._figs[i] = f
        return self._figs[i]

    def by_cap(self, i: int, pick: np.ndarray, tilt: np.ndarray | None = None, cap: float = P.SIZE_CAP) -> np.ndarray:
        w = np.zeros(len(self.cols))
        if len(pick):
            s = self.figures(i)["cap"][pick]
            who = pd.Series(self.panel.company[pick])              # two share classes split one company's value
            s = s / who.groupby(who).transform("size").fillna(1).to_numpy()
            s = np.where(s > 0, s, np.nanmedian(s)) * (1.0 if tilt is None else tilt[pick])
            raw = pd.Series(s)
            w[pick] = cap_weights(raw, pd.Series(max(cap, 1.0 / len(pick)), index=raw.index)).to_numpy()
        return w

    # the strategies ------------------------------------------------------------
    def EY(self, i, held):
        return self.equal(self.best(self.figures(i)["ep"], self.members(i), 0.20))

    def BM(self, i, held):
        bm = self.figures(i)["bm"]
        return self.by_cap(i, self.best(bm, self.members(i) & (bm > 0), 0.30))

    def _ebit_yield(self, i):
        f = self.figures(i)
        return ratio(f["ebit"], f["ev"])

    def AM(self, i, held):
        return self.equal(self.best(self._ebit_yield(i), self.members(i) & ~self.fin_util, n=30))

    def MF(self, i, held):
        f, y = self.figures(i), self._ebit_yield(i)
        roc = ratio(f["ebit"], f["capital"])
        ok = self.members(i) & ~self.fin_util & np.isfinite(y) & np.isfinite(roc)
        return self.equal(self.best(ranks(y, ok) + ranks(roc, ok), ok, n=30))

    def TV(self, i, held):
        f, ok = self.figures(i), self.members(i)
        parts = np.array([ranks(x, ok) for x in (f["bm"], f["ep"], f["sp"], ratio(f["ebitda"], f["ev"]),
                                                 ratio(f["cfo"], f["cap"]), f["payout"])])
        ok = ok & (np.isfinite(parts).sum(axis=0) >= 4)
        cheap = np.zeros(len(self.cols), bool)
        cheap[self.best(np.nan_to_num(parts, nan=0.5).mean(axis=0), ok, 0.10)] = True
        return self.equal(self.best(self.change(i, 126, 0), cheap, n=25))

    def VM(self, i, held):
        bm, mom = self.figures(i)["bm"], self.change(i, P.YEAR, P.MONTH)
        ok = self.members(i) & self.enough(i, P.YEAR) & np.isfinite(bm) & np.isfinite(mom)
        return self.by_cap(i, self.best(ranks(bm, ok) + ranks(mom, ok), ok, 1 / 3))

    def PY(self, i, held):
        return self.equal(self.best(self.figures(i)["payout"], self.members(i), 0.20))

    def CP(self, i, held):
        look = min(i, 756)
        ok = self.members(i) & self.enough(i, max(look, 504))
        calm = np.zeros(len(self.cols), bool)
        calm[self.best(-self.vol(i, look), ok, 0.50)] = True
        pay, mom = self.figures(i)["payout"], self.change(i, P.YEAR, P.MONTH)
        return self.equal(self.best(ranks(pay, calm) + ranks(mom, calm), calm, n=50))

    def GP(self, i, held):
        return self.by_cap(i, self.best(self.figures(i)["gpa"], self.members(i) & ~self.fin, 0.30))

    def GV(self, i, held):
        f = self.figures(i)
        ok = self.members(i) & ~self.fin & np.isfinite(f["gpa"]) & np.isfinite(f["bm"])
        return self.by_cap(i, self.best(ranks(f["gpa"], ok) + ranks(f["bm"], ok), ok, 0.30))

    def FS(self, i, held):
        f = self.figures(i)
        ok = self.members(i) & ~self.fin & (f["bm"] > 0) & np.isfinite(f["ni"]) & np.isfinite(f["cfo"])
        cheap = self.best(f["bm"], ok, 0.20)
        score = f_score(f["k"], f["gross"], f["gross_1y"])[cheap]
        order = np.argsort(-score, kind="stable")                  # cheapest first within a score
        return self.equal(cheap[order[: max(int((score >= 8).sum()), 10)]])

    def AG(self, i, held):
        f = self.figures(i)
        return self.equal(self.best(-ratio(f["assets"], f["assets_1y"]), self.members(i) & ~self.fin, 0.10))

    def AC(self, i, held):
        f = self.figures(i)
        accruals = ratio(f["ni"] - f["cfo"], (f["assets"] + f["assets_1y"]) / 2)
        return self.equal(self.best(-accruals, self.members(i) & ~self.fin, 0.10))

    def SU(self, i, held):
        return self.equal(self.best(self.figures(i)["sue"], self.members(i), 0.10))

    def SM(self, i, held):
        sue, mom = self.figures(i)["sue"], self.change(i, 126, 0)
        ok = self.members(i) & self.enough(i, 126) & np.isfinite(sue) & np.isfinite(mom)
        return self.equal(self.best(ranks(sue, ok) + ranks(mom, ok), ok, 0.10))

    def _index(self, i, parts: list[np.ndarray]):
        """S&P's factor indices: 100 best by the mean z-score, size x score, 5% a name."""
        ok = self.members(i)
        z = np.array([zscore(p, ok) for p in parts])
        ok = ok & (np.isfinite(z).sum(axis=0) >= 2)
        with np.errstate(invalid="ignore"):
            z = np.nansum(z, axis=0) / np.maximum(np.isfinite(z).sum(axis=0), 1)
        score = np.where(z >= 0, 1 + z, 1 / (1 - z))
        return self.by_cap(i, self.best(z, ok, n=100), tilt=score, cap=0.05)

    def QX(self, i, held):
        f = self.figures(i)
        roe = ratio(f["ni"], f["be"])
        accruals = ratio(f["noa"] - f["noa_1y"], (f["noa"] + f["noa_1y"]) / 2)
        return self._index(i, [roe, -accruals, -ratio(f["debt"], f["be"])])

    def EX(self, i, held):
        f = self.figures(i)
        return self._index(i, [f["bm"], f["ep"], f["sp"]])

    def ALL(self, i, held):
        """Every member by market value: not a strategy, a test of the market values."""
        return self.by_cap(i, np.flatnonzero(self.members(i) & np.isfinite(self.figures(i)["cap"])), cap=1.0)


# ── commands ─────────────────────────────────────────────────────────────────

_CACHE: str | None = None


def _init(cache: str) -> None:
    global _CACHE
    R._init_worker(None)
    _CACHE = cache


def make(offset: int) -> Fundamentals:
    d = Path(_CACHE)
    return Fundamentals(R._INP, R._french(), offset, pd.read_parquet(d / "fundamentals.parquet"),
                        pd.read_parquet(d / "floats.parquet"))


def cmd_run(args) -> None:
    P.run_all({**STRATEGIES, "ALL": ("All members by market value (a check)", None, 1)}, Path(args.out), args.workers,
              make, START, _init, (args.cache,))


def cmd_check(args) -> None:
    P.against_etfs(Path(args.out), (("ALL", "SPY"), ("QX", "SPHQ", "2016-04"), ("EX", "SPVU", "2015-11")))


def cmd_report(args) -> None:
    P.report(Path(args.out), Path(args.runs), STRATEGIES, prior=221, start=START, shown=("ALL",))


def cmd_data(args) -> None:
    """Coverage by year and market values against outside figures; no returns are read."""
    _init(args.cache)
    s = make(0)
    out = []
    for m, i in s.rows.items():
        if m < pd.Period("2011-02", "M") or m.month != 2:
            continue
        f, ok = s.figures(int(i)), s.members(int(i))
        nf = ok & ~s.fin
        out.append({"month": str(m), "members": int(ok.sum()),
                    **{c: float(np.isfinite(f[c][ok]).mean()) for c in ("cap", "bm", "ep", "sp", "cfo", "sue")},
                    **{c: float(np.isfinite(f[c][nf]).mean()) for c in ("ebit", "capital", "gross")}})
    print(pd.DataFrame(out).round(3).to_string(index=False))
    # Two ways to a market value, at each August: close x shares, and the public float carried by price.
    gaps, live = [], ~s.no_rows
    for m, i in s.rows.items():
        if m >= pd.Period("2011-08", "M") and m.month == 8:
            k, ok = s.panel.at(int(i)), s.members(int(i))
            q = (k["cap_shares"] / s.panel.outside[int(i)]).to_numpy(float)
            on = ok & np.isfinite(q)
            gaps.append({"month": str(m), "compared": int(on.sum()), "median": np.median(q[on]),
                         "within 15%": (np.abs(q[on] / np.median(q[on]) - 1) < 0.15).mean(),
                         "below 85%, still listed": (q[on & live] < 0.85).mean(),
                         "below 85%, gone": (q[on & ~live] < 0.85).mean(),
                         "rebuilt": int((k["rebuilt"].to_numpy(bool) & ok & k["cap"].notna().to_numpy()).sum())})
    print("\nClose x shares over public float carried by price:")
    print(pd.DataFrame(gaps).round(3).to_string(index=False))
    last = len(s.idx) - 1
    k = s.panel.at(last)
    caps = pd.read_csv(ROOT / "data" / "market_caps.csv").set_index("Symbol")["MarketCap"]
    r = (k["cap"][s.members(last)] / caps).dropna()
    print(f"\n{s.idx[last].date()}: {len(r)} members against Nasdaq's market values: median {r.median():.3f}, "
          f"within 5% {(abs(r - 1) < .05).mean():.1%}, within 15% {(abs(r - 1) < .15).mean():.1%}")
    print(r[abs(r - 1) >= .15].sort_values().round(2).to_dict())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("data", "run", "check", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--cache")
        sp.add_argument("--out")
        sp.add_argument("--runs")
        sp.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    logging.disable(logging.WARNING)
    {"data": cmd_data, "run": cmd_run, "check": cmd_check, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
