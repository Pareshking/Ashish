"""Stage 10's simulator and targets (scripts/research_published.py)."""

import numpy as np
import pandas as pd
import pytest

from scripts import research_published as P


def test_a_book_drifts_and_pays_for_its_trades():
    ret = np.zeros((6, 2))
    ret[2] = [0.10, 0.0]
    ret[3] = [0.10, 0.0]
    targets = {0: np.array([0.5, 0.5]), 3: np.array([0.0, 1.0])}
    r, log = P.simulate(lambda i, held: targets[i], [0, 3], ret, 5, cost_bps=100.0)
    # filled at row 1's close: row 1 earns nothing for it; row 2 starts it and pays 0.5%
    assert r[0] == pytest.approx(0.05 - 0.005)
    assert r[1] == pytest.approx((0.605 + 0.5) / 1.05 - 1)
    a = 0.605 / 1.105                                      # what the winner grew to
    assert log[1]["turnover"] == pytest.approx(a)
    assert r[3] == pytest.approx(-2 * a * 0.005)
    assert len(r) == 4


def test_a_tranche_replaces_only_its_share():
    ret = np.zeros((8, 2))
    w = {0: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0]), 4: np.array([0.0, 1.0])}
    _r, log = P.simulate(lambda i, held: w[i], [0, 2, 4], ret, 6, 0.0, tranches=2)
    assert [x["turnover"] for x in log] == pytest.approx([0.5, 0.5, 0.5])
    assert [x["max_w"] for x in log] == pytest.approx([1.0, 0.5, 1.0])


def test_cash_earns_bills_only_when_told():
    ret, rf = np.zeros((5, 1)), np.full(5, 0.01)
    flat = P.simulate(lambda i, h: np.zeros(1), [0], ret, 4, 0.0)[0]
    paid = P.simulate(lambda i, h: np.zeros(1), [0], ret, 4, 0.0, cash_ret=rf)[0]
    assert np.allclose(flat, 0) and np.allclose(paid, 0.01)


def test_half_and_half_is_reset_each_month():
    a, b = np.array([0.10, 0.10, 0.0]), np.zeros(3)
    r = P.pair_returns(a, b, np.array([True, False, True]), 100.0)
    assert r[0] == pytest.approx(0.05)
    assert r[1] == pytest.approx((1.21 + 1) / (1.10 + 1) - 1)
    assert r[2] == pytest.approx(-2 * (1.21 / 2.21 - 0.5) * 0.005)


def test_minimum_variance_meets_its_conditions():
    rng = np.random.default_rng(1)
    S = P.shrunk_covariance(rng.normal(0, rng.uniform(0.01, 0.04, 30), (252, 30)) + rng.normal(0, 0.01, (252, 1)))
    w = P.minimum_variance(S, 0.15)
    assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= 0.15 + 1e-9
    g = S @ w                                             # equal marginal risk inside the bounds
    inside = (w > 1e-6) & (w < 0.15 - 1e-6)
    lam = g[inside].mean()
    assert np.allclose(g[inside], lam, rtol=1e-4)
    assert (g[w <= 1e-6] >= lam * (1 - 1e-4)).all() and (g[w >= 0.15 - 1e-6] <= lam * (1 + 1e-4)).all()


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2008-01-01", periods=1100)
    cols = [f"S{i:03d}" for i in range(220)]
    drift = rng.normal(0.0003, 0.0006, len(cols))
    r = rng.normal(drift, rng.uniform(0.008, 0.03, len(cols)), (len(idx), len(cols)))
    close = pd.DataFrame(50 * np.exp(r.cumsum(axis=0)), idx, cols)
    vol = pd.DataFrame(rng.uniform(1e5, 1e7, (1, len(cols))).repeat(len(idx), 0), idx, cols)
    spy = pd.Series(np.exp(np.full(len(idx), 0.0004).cumsum()), idx)
    m = pd.period_range("2008-01", idx[-1], freq="M")
    ff3m = pd.DataFrame(rng.normal(0, 0.03, (len(m), 4)), m, ["Mkt-RF", "SMB", "HML", "RF"])
    ff3m["RF"] = 0.001
    fr = {"ff3_m": ff3m, "ff3_d": pd.DataFrame({"RF": 0.00005}, index=idx)}
    inp = {"close": close, "split_close": close, "volume": vol, "spy": spy, "membership": None,
           "sector_map": {c: f"Sec{i % 11}" for i, c in enumerate(cols)}}
    return inp, fr


def _signals(world, monkeypatch, cut=None):
    inp, fr = world
    if cut is not None:                                    # scramble everything after the signal
        rng = np.random.default_rng(9)
        inp = dict(inp)
        for k in ("close", "split_close", "volume"):
            d = inp[k].copy()
            d.iloc[cut + 1:] = d.iloc[cut + 1:] * rng.uniform(0.2, 5, d.iloc[cut + 1:].shape)
            inp[k] = d
        s = inp["spy"].copy()
        s.iloc[cut + 1:] *= 0.3
        inp["spy"] = s
    monkeypatch.setattr("src.engine.membership.members_on", lambda *a, **k: set(inp["close"].columns))
    return P.Signals(inp, fr, 0)


@pytest.mark.parametrize("name", list(P.STRATEGIES))
def test_targets_are_long_only_and_never_look_ahead(world, monkeypatch, name):
    s = _signals(world, monkeypatch)
    i = int(s.rows.iloc[-6])
    held = np.zeros(len(s.cols))
    w = getattr(s, name)(i, held)
    assert w.min() >= 0 and 0 < w.sum() <= 1 + 1e-9
    again = getattr(_signals(world, monkeypatch, cut=i), name)(i, held)
    assert np.allclose(w, again, atol=1e-7), name


def test_targets_hold_what_the_rules_say(world, monkeypatch):
    s = _signals(world, monkeypatch)
    i, held = int(s.rows.iloc[-6]), np.zeros(len(s.cols))
    n = {k: int((getattr(s, k)(i, held) > 1e-9).sum()) for k in P.STRATEGIES}
    assert (n["JT"], n["JTV"], n["GH"], n["NM"], n["QM"], n["CF"], n["LV"], n["MAD"], n["FL"]) == (
        22, 22, 66, 44, 11, 50, 100, 22, 8)
    assert s.JTV(i, held).max() <= P.SIZE_CAP + 1e-9 and s.JTM(i, held).max() <= P.SIZE_CAP + 1e-9
    assert len({s.sector[k] for k in np.flatnonzero(s.SEC(i, held))}) == 3
    s.spy = s.spy[::-1].copy()                             # a falling market
    assert s.DM(i, held).sum() == 0 and s.CL(i, held).sum() == 0
