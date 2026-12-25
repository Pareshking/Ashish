#!/usr/bin/env python3
"""Stage 10: published long-only strategies, run as published on the point-in-time
S&P 500, and half-and-half pairs of them (docs/MOMENTUM_PREREG.md, "Stage 10").

    python scripts/research_published.py run --out DIR [--workers 4]
    python scripts/research_published.py check --out DIR      # against real ETFs (Yahoo)
    python scripts/research_published.py report --out DIR --runs ENGINE_DIR

ENGINE_DIR holds the engine's runs of base, L and F2 at four offsets, 10 and 20
bps (scripts/research_prereg.py). Research only: nothing here touches the live book.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import research_prereg as R  # noqa: E402
from scripts.research_spmo import cap_weights  # noqa: E402

YEAR, MONTH = 252, 21
QUARTERLY, HALF_YEARLY = (2, 5, 8, 11), (5, 11)
SIZE_CAP = 0.15

# name: (what it is, signal months or None for every month, tranches)
STRATEGIES: dict[str, tuple[str, tuple[int, ...] | None, int]] = {
    "JT": ("12-1 momentum, top tenth, equal weight (Jegadeesh & Titman)", None, 1),
    "JTV": ("12-1 momentum, top tenth, size-weighted", None, 1),
    "GH": ("52-week high, top 30%, six-month hold (George & Hwang)", None, 6),
    "NM": ("12-7 momentum, top fifth, size-weighted (Novy-Marx)", None, 1),
    "RM": ("Residual momentum, top tenth (Blitz, Huij & Martens)", None, 1),
    "QM": ("Quantitative Momentum: 12-1, then the smoother half (Gray & Vogel)", QUARTERLY, 1),
    "CL": ("Stocks on the Move, monthly (Clenow)", None, 1),
    "CF": ("Conservative Formula without payout yield (Blitz & van Vliet)", QUARTERLY, 1),
    "LV": ("Low volatility, 100 names, inverse volatility (S&P index)", QUARTERLY, 1),
    "TF": ("Trend factor, top fifth (Han, Zhou & Zhu)", None, 1),
    "MAD": ("21/200-day average distance, top tenth (Avramov et al.)", None, 1),
    "SEC": ("Three best sectors by 12-month return (Faber)", None, 1),
    "TSM": ("Every stock whose own 12-month return beats T-bills (Lim et al.)", None, 1),
    "DM": ("Dual momentum: JT while the market beats T-bills (after Antonacci)", None, 1),
    "FL": ("Eight best six-month winners, twice a year (Foltice & Langer)", HALF_YEARLY, 1),
    "JTM": ("Top tenth by 12-1, minimum-variance weights (after Keller et al.)", None, 1),
}
CASH_EARNS_BILLS = {"DM"}
TF_LAGS = (3, 5, 10, 20, 50, 100, 200, 400)


def shrunk_covariance(X: np.ndarray) -> np.ndarray:
    """Ledoit & Wolf (2004): the sample covariance shrunk to a multiple of the identity."""
    X = X - X.mean(axis=0)
    t, n = X.shape
    S = X.T @ X / t
    mu = np.trace(S) / n
    d2 = ((S - mu * np.eye(n)) ** 2).sum() / n
    b2 = (((X ** 2).T @ (X ** 2)) / t - S ** 2).sum() / t / n
    a = min(b2, d2) / d2 if d2 > 0 else 0.0
    return a * mu * np.eye(n) + (1 - a) * S


def minimum_variance(S: np.ndarray, cap: float) -> np.ndarray:
    """Weights between 0 and ``cap``, summing to one, with the least w'Sw
    (accelerated projected gradient)."""
    def project(v):                                    # onto the capped simplex, by bisection
        lo, hi = v.min() - 1.0, v.max()
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.clip(v - mid, 0, cap).sum() > 1 else (lo, mid)
        w = np.clip(v - (lo + hi) / 2, 0, cap)
        return w / w.sum()

    step = 1.0 / np.linalg.eigvalsh(S)[-1]
    w = z = project(np.full(len(S), 1.0 / len(S)))
    k = 1.0
    for _ in range(3000):
        new = project(z - step * (S @ z))
        k2 = (1 + math.sqrt(1 + 4 * k * k)) / 2
        z = new + (k - 1) / k2 * (new - w)
        moved, w, k = np.abs(new - w).max(), new, k2
        if moved < 1e-9:
            break
    return w


# ── targets ──────────────────────────────────────────────────────────────────

class Signals:
    """Each strategy's target weights at a signal row, from data up to that row."""

    def __init__(self, inp: dict, fr: dict, offset: int):
        from src.engine.membership import members_on

        self.offset = offset
        self.close = inp["close"]
        self.cols = self.close.columns
        self.idx = self.close.index
        self.px = self.close.ffill(limit=5).to_numpy(float)       # a price within five sessions
        self.raw = self.close.to_numpy(float)
        ff = self.close.ffill()
        self.ret = ff.pct_change(fill_method=None).to_numpy(float)
        self.size = R.traded_value(inp["split_close"], inp["volume"]).ffill(limit=5).to_numpy(float)
        self.sector = np.array([inp["sector_map"].get(c, "Other") for c in self.cols])
        self.spy = inp["spy"].reindex(self.idx).ffill().to_numpy(float)
        bills = fr["ff3_d"]["RF"].reindex(self.idx.union(fr["ff3_d"].index)).ffill().reindex(self.idx)
        self.rf = bills.to_numpy(float)
        self.membership, self._members_on = inp["membership"], members_on
        self.rows = R.signal_rows(self.idx, offset)
        self._res = None
        self._ff3m = fr["ff3_m"]
        self._betas: dict[int, np.ndarray] = {}

    # helpers -----------------------------------------------------------------
    def members(self, i: int) -> np.ndarray:
        mem = self._members_on(self.membership, self.idx[i].date(), canonical=True) or set()
        return self.cols.isin(list(mem)) & np.isfinite(self.px[i])

    def enough(self, i: int, look: int, share: float = 0.9) -> np.ndarray:
        if i < look:
            return np.zeros(len(self.cols), bool)
        return np.isfinite(self.raw[i - look: i + 1]).sum(axis=0) >= share * (look + 1)

    def change(self, i: int, a: int, b: int) -> np.ndarray:
        """Return from a sessions ago to b sessions ago."""
        if i < a:
            return np.full(len(self.cols), np.nan)
        return self.px[i - b] / self.px[i - a] - 1.0

    def vol(self, i: int, look: int) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.nanstd(self.ret[max(i - look + 1, 0): i + 1], axis=0, ddof=1)

    def bills(self, i: int, look: int = YEAR) -> float:
        return float(np.prod(1 + self.rf[max(i - look + 1, 0): i + 1]) - 1)

    @staticmethod
    def best(score: np.ndarray, ok: np.ndarray, share: float | None = None, n: int | None = None) -> np.ndarray:
        """Positions of the best names by score, best first (ties by position)."""
        k = np.flatnonzero(ok & np.isfinite(score))
        n = n if n is not None else int(round(share * len(k)))
        return k[np.argsort(-score[k], kind="stable")][:n]

    def equal(self, pick: np.ndarray) -> np.ndarray:
        w = np.zeros(len(self.cols))
        if len(pick):
            w[pick] = 1.0 / len(pick)
        return w

    def sized(self, i: int, pick: np.ndarray, cap: float = SIZE_CAP) -> np.ndarray:
        w = np.zeros(len(self.cols))
        if len(pick):
            s = self.size[i, pick]
            s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))
            raw = pd.Series(s)
            w[pick] = cap_weights(raw, pd.Series(max(cap, 1.0 / len(pick)), index=raw.index)).to_numpy()
        return w

    # the strategies ------------------------------------------------------------
    def _jt(self, i):
        return self.best(self.change(i, YEAR, MONTH), self.members(i) & self.enough(i, YEAR), 0.10)

    def JT(self, i, held):
        return self.equal(self._jt(i))

    def JTV(self, i, held):
        return self.sized(i, self._jt(i))

    def GH(self, i, held):
        with np.errstate(invalid="ignore"):
            high = np.nanmax(self.raw[max(i - YEAR + 1, 0): i + 1], axis=0)
        return self.equal(self.best(self.px[i] / high, self.members(i) & self.enough(i, YEAR), 0.30))

    def NM(self, i, held):
        return self.sized(i, self.best(self.change(i, YEAR, 126), self.members(i) & self.enough(i, YEAR), 0.20))

    def RM(self, i, held):
        if self._res is None:
            self._res = R.residual_scores(self.close, self._ff3m)
        r = self._res.get(pd.Period(self.idx[i], "M"))
        return self.equal(self.best(r.reindex(self.cols).to_numpy(float), self.members(i), 0.10))

    def QM(self, i, held):
        pick = self._jt(i)
        win = self.ret[i - YEAR + 1: i - MONTH + 1][:, pick]
        pret = self.change(i, YEAR, MONTH)[pick]
        disc = np.sign(pret) * ((win < 0).mean(axis=0) - (win > 0).mean(axis=0))
        return self.equal(pick[np.argsort(disc, kind="stable")][: int(math.ceil(len(pick) / 2))])

    def CL(self, i, held):
        look = 90
        y = np.log(self.px[i - look + 1: i + 1])
        x = np.arange(look) - (look - 1) / 2
        dy = y - y.mean(axis=0)
        slope = x @ dy / (x @ x)
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = (slope ** 2) * (x @ x) / (dy ** 2).sum(axis=0)
            score = (np.exp(slope * YEAR) - 1) * r2
        mem = self.members(i) & self.enough(i, 100)
        top = np.zeros(len(self.cols), bool)
        top[self.best(score, mem, 0.20)] = True
        with np.errstate(invalid="ignore"):
            ok = (top & (self.px[i] >= np.nanmean(self.raw[i - 99: i + 1], axis=0))
                  & (np.nanmax(np.abs(self.ret[i - look + 1: i + 1]), axis=0) <= 0.15))
            atr = np.nanmean(np.abs(self.ret[i - 19: i + 1]), axis=0)
        up = self.spy[i] >= self.spy[i - 199: i + 1].mean()
        order = list(self.best(score, ok & (held > 0), n=10 ** 6))
        if up:
            order += list(self.best(score, ok & ~(held > 0), n=10 ** 6))
        w, left = np.zeros(len(self.cols)), 1.0
        for k in order:
            size = min(0.001 / atr[k], left) if atr[k] > 0 else 0.0
            w[k] = size
            left -= size
            if left <= 1e-9:
                break
        return w

    def CF(self, i, held):
        look = 756 if i >= 756 else i
        mem = self.members(i) & self.enough(i, max(look, 504))
        calm = np.zeros(len(self.cols), bool)
        calm[self.best(-self.vol(i, look), mem, 0.50)] = True
        return self.equal(self.best(self.change(i, YEAR, MONTH), calm, n=50))

    def LV(self, i, held):
        v = self.vol(i, YEAR)
        pick = self.best(-v, self.members(i) & self.enough(i, YEAR) & (v > 0), n=100)
        w = np.zeros(len(self.cols))
        w[pick] = (1 / v[pick]) / (1 / v[pick]).sum()
        return w

    def _averages(self, i: int) -> np.ndarray:
        return np.array([self.px[i - k + 1: i + 1].mean(axis=0) / self.px[i] if i >= k else
                         np.full(len(self.cols), np.nan) for k in TF_LAGS]).T

    def _beta(self, m: pd.Period) -> np.ndarray | None:
        """The month's coefficients: return over month m on the averages at its start."""
        if m not in self.rows.index or (m - 1) not in self.rows.index:
            return None
        if m not in self._betas:
            a, b = int(self.rows[m - 1]), int(self.rows[m])
            out = None
            if a >= max(TF_LAGS):
                X, y = self._averages(a), self.px[b] / self.px[a] - 1
                ok = self.members(a) & np.isfinite(X).all(axis=1) & np.isfinite(y)
                if ok.sum() > 100:
                    out = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), X[ok]]), y[ok], rcond=None)[0][1:]
            self._betas[m] = out
        return self._betas[m]

    def TF(self, i, held):
        m = pd.Period(self.idx[i], "M")
        betas = [b for b in (self._beta(m - k) for k in range(12)) if b is not None]
        if len(betas) < 6:
            raise RuntimeError(f"trend factor: {len(betas)} months of coefficients at {self.idx[i].date()}")
        return self.equal(self.best(self._averages(i) @ np.mean(betas, axis=0), self.members(i), 0.20))

    def MAD(self, i, held):
        s = self.px[i - 20: i + 1].mean(axis=0) / self.px[i - 199: i + 1].mean(axis=0)
        return self.equal(self.best(s, self.members(i) & self.enough(i, 200), 0.10))

    def SEC(self, i, held):
        r = self.change(i, YEAR, 0)
        ok = self.members(i) & self.enough(i, YEAR) & np.isfinite(r)
        then = np.nan_to_num(self.size[i - YEAR])                 # weights before the return, not after it
        score = {}
        for s in sorted(set(self.sector[ok]) - {"Other"}):
            k = ok & (self.sector == s) & (then > 0)
            if k.sum() >= 5:
                score[s] = float((r[k] * then[k]).sum() / then[k].sum())
        w = np.zeros(len(self.cols))
        for s in sorted(score, key=lambda s: -score[s])[:3]:
            w += self.sized(i, np.flatnonzero(ok & (self.sector == s)), cap=3 * SIZE_CAP) / 3
        return w

    def TSM(self, i, held):
        r = self.change(i, YEAR, 0)
        with np.errstate(invalid="ignore"):
            return self.equal(np.flatnonzero(self.members(i) & self.enough(i, YEAR) & (r > self.bills(i))))

    def DM(self, i, held):
        if self.spy[i] / self.spy[i - YEAR] - 1 <= self.bills(i):
            return np.zeros(len(self.cols))
        return self.JT(i, held)

    def FL(self, i, held):
        return self.equal(self.best(self.change(i, 126, 0), self.members(i) & self.enough(i, 126), n=8))

    def JTM(self, i, held):
        pick = self._jt(i)
        S = shrunk_covariance(np.nan_to_num(self.ret[i - YEAR + 1: i + 1][:, pick]))
        w = np.zeros(len(self.cols))
        w[pick] = minimum_variance(S, SIZE_CAP)
        return w


# ── simulation ───────────────────────────────────────────────────────────────

def simulate(target, rebalances: list[int], ret: np.ndarray, end: int, cost_bps: float, tranches: int = 1,
             cash_ret: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Daily net returns of a drifting book, rows first fill + 1 .. end.

    ``target(i, held)`` gives the weights at signal row i, filled at the close of
    row i + 1. With tranches, each rebalance replaces one of them in turn; the
    first fills them all. A trade costs half of ``cost_bps`` a side.
    """
    growth = 1.0 + np.nan_to_num(ret)
    n = ret.shape[1]
    books = np.zeros((tranches, n))
    cash = np.zeros(tranches)
    out, log = [], []
    for j, i in enumerate(rebalances):
        fill = i + 1
        last = rebalances[j + 1] + 1 if j + 1 < len(rebalances) else end
        w = target(i, books.sum(axis=0))
        assert w.min() >= 0 and w.sum() <= 1 + 1e-9, (i, w.min(), w.sum())
        before = books.sum(axis=0)
        for t in (range(tranches) if j == 0 else (j % tranches,)):
            worth = 1.0 / tranches if j == 0 else books[t].sum() + cash[t]
            books[t], cash[t] = w * worth, (1 - w.sum()) * worth
        now = books.sum(axis=0)
        traded = float(np.abs(now - before).sum())
        log.append({"row": i, "names": int((now > 0).sum()), "max_w": float(now.max()), "invested": float(now.sum()),
                    "turnover": traded / 2})
        held = np.flatnonzero(now > 0)
        g = np.cumprod(growth[fill + 1: last + 1][:, held], axis=0)
        c = np.cumprod(1 + cash_ret[fill + 1: last + 1]) if cash_ret is not None else np.ones(last - fill)
        value = np.concatenate([[1.0], g @ now[held] + c * cash.sum()])
        r = value[1:] / value[:-1] - 1
        r[0] -= traded * cost_bps / 2 / 1e4
        out.append(r)
        books[:, held] *= g[-1]
        cash *= c[-1]
        books, cash = books / value[-1], cash / value[-1]
    return np.concatenate(out), log


def rebalance_rows(rows: pd.Series, first: pd.Period, end: pd.Period, months: tuple[int, ...] | None) -> list[int]:
    return [int(r) for m, r in rows.items()
            if first <= m < end and (m == first or months is None or m.month in months)]


_S: dict[int, Signals] = {}


def make(offset: int) -> Signals:
    return Signals(R._INP, R._french(), offset)


def _one(name: str, spec: tuple, offset: int, out: str, make_signals, first: pd.Period | None) -> str:
    inp = R._INP
    if offset not in _S:
        _S[offset] = make_signals(offset)
    s = _S[offset]
    _text, months, tranches = spec
    reb = rebalance_rows(s.rows, first or inp["m0"], inp["end_month"], months)
    end = int(s.idx.get_loc(inp["end_date"]))
    seen: dict[int, np.ndarray] = {}

    def target(i, held):
        if name == "CL":                      # depends on what is held
            return s.CL(i, held)
        if i not in seen:
            seen[i] = getattr(s, name)(i, held)
        return seen[i]

    for c in R.COSTS:
        r, log = simulate(target, reb, s.ret, end, c, tranches, s.rf if name in CASH_EARNS_BILLS else None)
        dates = s.idx[reb[0] + 2: end + 1]
        lab = R.run_label(name, offset, c)
        pd.Series(r, index=dates, name="net").to_frame().to_parquet(Path(out) / "runs" / f"{lab}.parquet")
        g = pd.DataFrame(log)
        g["signal"] = s.idx[g["row"]]
        g.to_csv(Path(out) / "runs" / f"{lab}.rebalances.csv", index=False)
    return f"{name}_o{offset}"


def run_all(strategies: dict, out: Path, workers: int, make_signals, first: pd.Period | None = None,
            init=R._init_worker, initargs: tuple = (None,)) -> None:
    (out / "runs").mkdir(parents=True, exist_ok=True)
    # by offset, so that each worker keeps one offset's tables
    todo = [(n, o) for o in R.OFFSETS for n in strategies
            if not (out / "runs" / f"{R.run_label(n, o, R.COSTS[-1])}.rebalances.csv").exists()]
    with ProcessPoolExecutor(workers, initializer=init, initargs=initargs) as pool:
        futs = {pool.submit(_one, n, strategies[n], o, str(out), make_signals, first): (n, o) for n, o in todo}
        for f, k in futs.items():
            try:
                print(f.result(), flush=True)
            except Exception as exc:  # noqa: BLE001 - report and carry on
                print(k, "FAILED:", type(exc).__name__, exc, flush=True)


def cmd_run(args) -> None:
    run_all(STRATEGIES, Path(args.out), args.workers, make)


# ── checks ───────────────────────────────────────────────────────────────────

def cmd_check(args) -> None:
    against_etfs(Path(args.out), (("LV", "SPLV"), ("JTV", "MTUM")))


def against_etfs(out: Path, pairs: tuple[tuple[str, ...], ...]) -> None:
    """Monthly returns beside a fund's: (strategy, fund[, first month the fund followed the index])."""
    import yfinance as yf

    res = {}
    for name, etf, *since in pairs:
        r = pd.read_parquet(out / "runs" / f"{R.run_label(name, 0, 10.0)}.parquet")["net"]
        px = yf.download(etf, start="2011-01-01", auto_adjust=True, progress=False)["Close"]
        px = (px.iloc[:, 0] if isinstance(px, pd.DataFrame) else px).dropna()
        a = (1 + r).groupby(r.index.to_period("M")).prod() - 1
        b = px.resample("ME").last().pct_change().dropna()
        b.index = b.index.to_period("M")
        m = pd.concat([a, b], axis=1, keys=["ours", "etf"]).dropna().iloc[1:]
        m = m[m.index >= pd.Period(since[0], "M")] if since else m
        if m.empty:
            res[name] = {"ticker": etf, "months": 0}
            continue
        res[name] = {"ticker": etf, "months": len(m), "first": str(m.index[0]), "last": str(m.index[-1]),
                     "corr": float(m.corr().iloc[0, 1]),
                     **{k: float((1 + m[k]).prod() ** (12 / len(m)) - 1) for k in ("ours", "etf")}}
    (out / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ── report ───────────────────────────────────────────────────────────────────

def pair_returns(a: np.ndarray, b: np.ndarray, reset: np.ndarray, cost_bps: float) -> np.ndarray:
    """Half and half, set back to half at the close before each ``reset`` row."""
    out = np.empty(len(a))
    starts, half = np.flatnonzero(reset), 0.5
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else len(a)
        ga, gb = np.cumprod(1 + a[s:e]), np.cumprod(1 + b[s:e])
        v = np.concatenate([[1.0], (ga + gb) / 2])
        out[s:e] = v[1:] / v[:-1] - 1
        if j:
            out[s] -= 2 * abs(half - 0.5) * cost_bps / 2 / 1e4
        half = ga[-1] / (ga[-1] + gb[-1])
    return out


def _judge(g10: dict, g20: dict) -> tuple[str, list[str]]:
    why = []
    if not (g10["h1"] > R.EPS and g10["h2"] > R.EPS):
        why.append("not ahead in both halves")
    if g10["p"] < 0.90:
        why.append(f"ahead in {g10['p']:.0%} of draws")
    if not all(v > R.EPS for v in g10["by_offset"]):
        why.append("behind at an offset")
    if not g20["cagr"] > R.EPS:
        why.append("behind at 20 bps")
    if g10["mdd"] < -0.02:
        why.append(f"drawdown {-g10['mdd'] * 100:.1f} pts deeper")
    if not why:
        return "better", why
    if (g10["h1"] <= 0 and g10["h2"] <= 0) or g10["p"] <= 0.20:
        return "reject", why
    return "inconclusive", why


def cmd_report(args) -> None:
    report(Path(args.out), Path(args.runs), STRATEGIES, prior=68)


def report(out: Path, eng: Path, strategies: dict, prior: int, start: pd.Period | None = None,
           shown: tuple[str, ...] = ()) -> None:
    """Both parts. ``prior``: books tried in earlier stages (for the deflated Sharpe);
    ``start``: the first signal's month when it is not the engine's own; ``shown``: runs
    beside them that are not among those tried."""
    from scripts.research_prereg_stage2 import deflated_sharpe
    from src.loaders import benchmark_store

    s2 = json.loads((eng / "meta.json").read_text())["section2"]
    d0, end = pd.Timestamp(s2["common_first_fill_d0"]), pd.Timestamp(s2["end_date"])
    if start is not None:                       # the session of the offset-0 fill
        s = pd.read_csv(out / "runs" / f"{R.run_label(next(iter(strategies)), 0, 10.0)}.rebalances.csv")["signal"]
        first = pd.read_parquet(out / "runs" / f"{R.run_label(next(iter(strategies)), 0, 10.0)}.parquet").index[0]
        assert pd.Period(s.iloc[0], "M") == start
        d0 = first - pd.Timedelta(days=1)
    rf_d = R.load_french()["ff3_d"]["RF"]
    spy = pd.to_numeric(benchmark_store.history("max", "SPY_TR"), errors="coerce").dropna().pct_change(fill_method=None)
    ours, refs = list(strategies), ["L", "base", "F2"]
    names = [*ours, *shown, *refs]
    X = {}
    for c in R.COSTS:
        cols = {(n, o): pd.read_parquet((eng if n in refs else out) / "runs" / f"{R.run_label(n, o, c)}.parquet")["net"]
                for n in names for o in R.OFFSETS}
        cols[("SPY", 0)] = spy
        x = pd.concat(cols, axis=1, sort=True)
        X[c] = x[(x.index > d0) & (x.index <= end)]
        assert not X[c].isna().any().any(), X[c].isna().sum()[lambda v: v > 0]
    turn = {}
    for n in [*ours, *shown]:
        g = [pd.read_csv(out / "runs" / f"{R.run_label(n, o, 10.0)}.rebalances.csv") for o in R.OFFSETS]
        years = len(X[10.0]) / YEAR
        turn[n] = {"turnover": float(np.mean([x["turnover"].iloc[1:].sum() / years for x in g])),
                   "names": float(np.mean([x["names"].mean() for x in g])),
                   "max_w": float(max(x["max_w"].max() for x in g)),
                   "invested": float(np.mean([x["invested"].mean() for x in g]))}
    for n in refs:
        g = [pd.read_parquet(eng / "runs" / f"{R.run_label(n, o, 10.0)}.monthly.parquet") for o in R.OFFSETS]
        g = [x[pd.to_datetime(x["Period End"]) > d0] for x in g]
        turn[n] = {"turnover": float(np.mean([x["Turnover %"].iloc[1:].sum() / 100 / (len(X[10.0]) / YEAR) for x in g])),
                   "names": 20.0}

    results: dict = {}
    for sname, start in (("primary", d0), ("secondary", pd.Timestamp("2019-12-31"))):
        st = {}
        for c in R.COSTS:
            x = X[c][X[c].index > start]
            A, col = x.to_numpy(), {k: i for i, k in enumerate(x.columns)}
            rf = rf_d.reindex(x.index).ffill().fillna(rf_d.iloc[-1]).to_numpy()
            T = len(A)

            def mean_of(arr, n, col=col):
                return arr[..., col[("SPY", 0)]] if n == "SPY" else np.mean([arr[..., col[(n, o)]] for o in R.OFFSETS], axis=0)

            met = R._metrics(A, rf)
            h1, h2 = R._cagr(A[: T // 2]), R._cagr(A[T // 2:])
            rng = np.random.default_rng(R.SEED)
            boot = np.empty((R.N_DRAWS, A.shape[1]))
            for i in range(R.N_DRAWS):
                boot[i] = R._cagr(A[R.block_indices(T, R.BLOCK, rng)])
            rows = {n: {m: float(mean_of(met[m], n)) for m in ("cagr", "mdd", "sharpe")} for n in [*names, "SPY"]}
            for n in names:
                rows[n]["range"] = [float(min(met["cagr"][col[(n, o)]] for o in R.OFFSETS)),
                                    float(max(met["cagr"][col[(n, o)]] for o in R.OFFSETS))]
            gaps, rc = {}, {}
            for vs in ("L", "SPY"):
                star = []
                for n in names:
                    if n == vs:
                        continue
                    b = mean_of(boot, n) - mean_of(boot, vs)
                    g = {"cagr": rows[n]["cagr"] - rows[vs]["cagr"], "mdd": rows[n]["mdd"] - rows[vs]["mdd"],
                         "h1": float(mean_of(h1, n) - mean_of(h1, vs)), "h2": float(mean_of(h2, n) - mean_of(h2, vs)),
                         "p": float((b > R.EPS).mean()), "lo": float(np.percentile(b, 5)), "hi": float(np.percentile(b, 95)),
                         "by_offset": [float(met["cagr"][col[(n, o)]] - met["cagr"][col[(vs, o) if vs != "SPY" else ("SPY", 0)]])
                                       for o in R.OFFSETS]}
                    gaps[f"{n}|{vs}"] = g
                    if n in strategies:
                        star.append(b - g["cagr"])
                best = max(ours, key=lambda n, vs=vs: gaps[f"{n}|{vs}"]["cagr"])
                rc[vs] = {"best": best, "gap": gaps[f"{best}|{vs}"]["cagr"],
                          "p": float((np.max(star, axis=0) >= gaps[f"{best}|{vs}"]["cagr"]).mean())}
            st[c] = {"rows": rows, "gaps": gaps, "reality_check": rc, "first": str(x.index[0].date()),
                     "last": str(x.index[-1].date()), "half": str(x.index[T // 2].date())}
        st["verdicts"] = {f"{n}|{vs}": _judge(st[10.0]["gaps"][f"{n}|{vs}"], st[20.0]["gaps"][f"{n}|{vs}"])
                          for vs in ("L", "SPY") for n in names if n != vs}
        results[sname] = st

    # Part B ------------------------------------------------------------------
    pool = [*ours, "L"]
    combos = [(n,) for n in pool] + list(combinations(pool, 2))
    dates = X[10.0].index
    months = dates.to_period("M")
    reset = np.r_[True, months[1:] != months[:-1]]
    ins = np.asarray(dates <= pd.Timestamp("2019-12-31"))
    rf = rf_d.reindex(dates).ffill().fillna(rf_d.iloc[-1]).to_numpy()

    def series(k: tuple, c: float) -> np.ndarray:
        a = X[c]
        return np.column_stack([a[(k[0], o)].to_numpy() if len(k) == 1 else
                                pair_returns(a[(k[0], o)].to_numpy(), a[(k[1], o)].to_numpy(), reset, c)
                                for o in R.OFFSETS])

    B = {k: series(k, 10.0) for k in [*combos, ("F2",), ("F2", "L")]}
    tab = {}
    for k, a in B.items():
        i_, o_ = R._metrics(a[ins], rf[ins]), R._metrics(a[~ins], rf[~ins])
        tab[k] = {**{f"in_{m}": float(v.mean()) for m, v in i_.items()}, **{f"out_{m}": float(v.mean()) for m, v in o_.items()}}
    limit = tab[("L",)]["in_mdd"] - 0.02
    ok = [k for k in combos if tab[k]["in_mdd"] >= limit]
    chosen = max(ok, key=lambda k: (round(tab[k]["in_cagr"], 10), -len(k)))
    t = pd.DataFrame({"+".join(k): tab[k] for k in combos}).T
    rank = t["out_cagr"].rank(ascending=False)
    corr = {m: float(t[f"in_{m}"].rank().corr(t[f"out_{m}"].rank())) for m in ("cagr", "sharpe", "mdd")}
    a, b, a20, b20 = B[chosen][~ins], B[("L",)][~ins], series(chosen, 20.0)[~ins], series(("L",), 20.0)[~ins]
    s_out = X[10.0][("SPY", 0)].to_numpy()[~ins]
    rng = np.random.default_rng(R.SEED)
    d_L, d_S = [], []
    for _ in range(R.N_DRAWS):
        ix = R.block_indices(len(a), R.BLOCK, rng)
        ca = R._cagr(a[ix]).mean()
        d_L.append(ca - R._cagr(b[ix]).mean())
        d_S.append(ca - float(R._cagr(s_out[ix, None])[0]))
    ex = B[chosen][ins] - rf[ins][:, None]
    z = (ex - ex.mean(axis=0)) / ex.std(axis=0)
    sharpes = [tab[k]["in_sharpe"] for k in combos]
    dsr = deflated_sharpe(tab[chosen]["in_sharpe"], sharpes, int(ins.sum()), float((z ** 3).mean()), float((z ** 4).mean()))
    # The variance is that of the books here; the number tried counts the earlier stages too.
    from statistics import NormalDist
    q, nn = NormalDist().inv_cdf, len(combos) + prior
    sr0 = math.sqrt(dsr["var_sr_daily"]) * ((1 - 0.5772156649) * q(1 - 1 / nn) + 0.5772156649 * q(1 - 1 / (nn * math.e)))
    sr = dsr["sr_daily"]
    dsr.update(N=nn, sr0_daily=sr0, sr0_annual=sr0 * math.sqrt(YEAR), dsr=float(NormalDist().cdf(
        (sr - sr0) * math.sqrt(dsr["T"] - 1) / math.sqrt(1 - dsr["skew"] * sr + (dsr["kurt"] - 1) / 4 * sr * sr))))
    c_o, l_o = R._cagr(a), R._cagr(b)
    partb = {"books": len(combos), "allowed": len(ok), "chosen": "+".join(chosen), "in": tab[chosen], "L": tab[("L",)],
             "gap_cagr": float((c_o - l_o).mean()), "gap_sharpe": tab[chosen]["out_sharpe"] - tab[("L",)]["out_sharpe"],
             "by_offset": [float(v) for v in c_o - l_o], "gap_20": float((R._cagr(a20) - R._cagr(b20)).mean()),
             "gap_mdd": tab[chosen]["out_mdd"] - tab[("L",)]["out_mdd"], "p_L": float((np.array(d_L) > 0).mean()),
             "p_SPY": float((np.array(d_S) > 0).mean()), "out_rank": int(rank["+".join(chosen)]), "rank_corr": corr, "dsr": dsr,
             "F2": tab[("F2",)], "F2+L": tab[("F2", "L")]}
    partb["pass"] = bool(partb["gap_cagr"] > 0 and partb["gap_sharpe"] > 0 and partb["p_L"] >= 0.9 and min(partb["by_offset"]) > 0
                         and partb["gap_20"] > 0 and partb["gap_mdd"] >= -0.02 and dsr["dsr"] >= 0.95)
    t.to_csv(out / "combos.csv")

    L = []
    for sname, st in results.items():
        r10, g, v = st[10.0]["rows"], st[10.0]["gaps"], st["verdicts"]
        L += [f"#### {sname.title()} sample ({st[10.0]['first']} to {st[10.0]['last']}, halves split {st[10.0]['half']})", "",
              "| | A year | By start date | Max DD | Sharpe | Names | Turnover | vs L (90% range) | Ahead of L | H1 / H2 vs L | "
              "At 20 bps | vs S&P 500 | Ahead of it | Against L | Against the S&P 500 |", "|" + "---|" * 15]
        for n in sorted(names, key=lambda n: -r10[n]["cagr"]):
            x, u = r10[n], turn[n]
            head = (f"| {n} | {x['cagr']:.2%} | {x['range'][0]:.1%} to {x['range'][1]:.1%} | {x['mdd']:.1%} | {x['sharpe']:.2f} | "
                    f"{u['names']:.0f} | {u['turnover']:.0%} |")
            s = g[f"{n}|SPY"]
            tail = f" {s['cagr'] * 100:+.2f} | {s['p']:.0%} |"
            if n == "L":
                L.append(head + " | | | |" + tail + f" | {v[f'{n}|SPY'][0]} |")
                continue
            k = g[f"{n}|L"]
            L.append(head + f" {k['cagr'] * 100:+.2f} ({k['lo'] * 100:+.1f} to {k['hi'] * 100:+.1f}) | {k['p']:.0%} | "
                     f"{k['h1'] * 100:+.1f} / {k['h2'] * 100:+.1f} | {st[20.0]['gaps'][f'{n}|L']['cagr'] * 100:+.2f} |" + tail
                     + f" **{v[f'{n}|L'][0]}** | {v[f'{n}|SPY'][0]} |")
        x = r10["SPY"]
        L += [f"| S&P 500 with dividends | {x['cagr']:.2%} | | {x['mdd']:.1%} | {x['sharpe']:.2f} |" + " |" * 10, ""]
        for vs, c in st[10.0]["reality_check"].items():
            L.append(f"Reality check vs {vs}: best {c['best']} {c['gap'] * 100:+.2f} pts, p = {c['p']:.2f}.")
        L += ["", "Why not: " + "; ".join(f"{n} vs {k.split('|')[1]}: {', '.join(w[1])}" for k, w in v.items()
                                          for n in [k.split('|')[0]] if w[1]) + ".", ""]
    L += ["#### Part B", "", "```", json.dumps(partb, indent=1), "```", "", "Top ten by 2011-2019, and their later rank:", "",
          t.assign(out_rank=rank).sort_values("in_cagr", ascending=False).head(10).round(4).to_string(), "",
          "Top ten by 2020 onward, and their earlier rank:", "",
          t.assign(in_rank=t["in_cagr"].rank(ascending=False)).sort_values("out_cagr", ascending=False).head(10).round(4).to_string()]
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "results.json").write_text(json.dumps({"results": results, "turnover": turn, "part_b": partb},
                                                 indent=1, default=str))
    print("\n".join(L))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True)
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--runs")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    {"run": cmd_run, "check": cmd_check, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
