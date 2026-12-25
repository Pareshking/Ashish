"""Stage 11's targets (scripts/research_fundamental.py) on made-up companies."""

import numpy as np
import pandas as pd
import pytest

from scripts import research_fundamental as F

COLS = [f"S{i:03d}" for i in range(220)]
MONEY = ["ni", "rev", "gp", "cogs", "opinc", "pretax", "interest", "da", "cfo", "div", "buyback", "issue", "assets",
         "equity", "pref", "minority", "ca", "cl", "cash", "ltd", "std", "ppe"]


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2008-01-01", periods=1100)
    r = rng.normal(0.0003, rng.uniform(0.008, 0.03, len(COLS)), (len(idx), len(COLS)))
    close = pd.DataFrame(50 * np.exp(r.cumsum(axis=0)), idx, COLS)
    rows = []
    for q, end in enumerate(pd.date_range("2008-03-31", idx[-1], freq="QE")):
        v = pd.DataFrame(rng.lognormal(20, 0.6, (len(COLS), 2 * len(MONEY))), COLS, MONEY + [f"{m}_1y" for m in MONEY])
        v["equity"], v["ni"] = v["assets"] * 0.5, v["rev"] * rng.normal(0.08, 0.06, len(COLS))
        v["pref"] = 0.0
        v["shares"] = v["shares_1y"] = v["cover_shares"] = 5e7
        v["dni"], v["dni_sd"] = rng.normal(0, 1, len(COLS)), 1.0
        rows.append(v.rename_axis("Symbol").reset_index().assign(filed=end + pd.Timedelta(days=35), period=end))
    fund = pd.concat(rows, ignore_index=True)
    inp = {"close": close, "split_close": close, "volume": close * 0 + 1e6, "spy": close.mean(axis=1), "membership": None,
           "sector_map": {c: ["Financials", "Utilities", "Energy", "Industrials"][i % 4] for i, c in enumerate(COLS)}}
    fr = {"ff3_m": None, "ff3_d": pd.DataFrame({"RF": 0.00005}, index=idx)}
    return inp, fr, fund


def signals(world, monkeypatch, cut=None):
    inp, fr, fund = world
    if cut is not None:                                    # scramble every price and filing after the signal
        rng, inp, day = np.random.default_rng(9), dict(inp), inp["close"].index[cut]
        d = inp["close"].copy()
        d.iloc[cut + 1:] *= rng.uniform(0.2, 5, d.iloc[cut + 1:].shape)
        inp["close"] = inp["split_close"] = d
        fund, late = fund.copy(), fund["filed"] >= day
        num = [c for c in fund.columns if c not in ("Symbol", "filed", "period")]
        fund.loc[late, num] = fund.loc[late, num] * rng.uniform(0.2, 5, (int(late.sum()), len(num)))
    monkeypatch.setattr("src.engine.membership.members_on", lambda *a, **k: set(COLS))
    monkeypatch.setattr("src.loaders.price_store.read_actions",
                        lambda *a, **k: pd.DataFrame({"Date": pd.to_datetime([]), "Symbol": pd.Series(dtype=str),
                                                      "Dividend": [], "Split": []}))
    monkeypatch.setattr("src.loaders.price_store.active_corrections",
                        lambda *a, **k: pd.DataFrame({"Symbol": pd.Series(dtype=str), "ExDate": [], "Factor": []}))
    return F.Fundamentals(inp, fr, 0, fund, pd.DataFrame(
        {"Symbol": pd.Series(dtype=str), "end": pd.to_datetime([]), "val": [], "filed": pd.to_datetime([])}))


@pytest.mark.parametrize("name", [*F.STRATEGIES, "ALL"])
def test_targets_are_long_only_and_never_look_ahead(world, monkeypatch, name):
    s = signals(world, monkeypatch)
    i, held = int(s.rows.iloc[-6]), np.zeros(len(COLS))
    w = getattr(s, name)(i, held)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert np.allclose(w, getattr(signals(world, monkeypatch, cut=i), name)(i, held), atol=1e-9), name


def test_targets_hold_what_the_rules_say(world, monkeypatch):
    s = signals(world, monkeypatch)
    i, held = int(s.rows.iloc[-6]), np.zeros(len(COLS))
    w = {k: getattr(s, k)(i, held) for k in F.STRATEGIES}
    n = {k: int((v > 0).sum()) for k, v in w.items()}
    assert (n["EY"], n["BM"], n["AM"], n["MF"], n["TV"], n["VM"], n["PY"], n["CP"]) == (44, 66, 30, 30, 22, 73, 44, 50)
    assert (n["SU"], n["SM"], n["QX"], n["EX"]) == (22, 22, 100, 100) and n["FS"] >= 10
    for k in ("AM", "MF"):
        assert not (w[k][s.fin_util] > 0).any()
    for k in ("GP", "GV", "FS", "AG", "AC"):
        assert not (w[k][s.fin] > 0).any()
    assert w["QX"].max() <= 0.05 + 1e-9 and w["BM"].max() <= 0.15 + 1e-9
    f = s.figures(i)
    assert f["ep"][w["EY"] > 0].min() >= np.nanmax(f["ep"][w["EY"] == 0])
    assert f["sue"][w["SU"] > 0].min() >= np.nanmax(f["sue"][w["SU"] == 0])


def test_two_share_classes_split_one_value(world, monkeypatch):
    s = signals(world, monkeypatch)
    i = int(s.rows.iloc[-6])
    s.panel.company = np.arange(len(COLS))
    apart = s.by_cap(i, np.arange(100), cap=1.0)
    s.panel.company[1] = s.panel.company[0]
    joined = s.by_cap(i, np.arange(100), cap=1.0)
    assert joined[0] / joined[5] == pytest.approx(apart[0] / apart[5] / 2)
