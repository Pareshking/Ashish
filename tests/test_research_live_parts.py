"""Stage 14's switches (scripts/research_live_parts.py)."""

import numpy as np
import pandas as pd
import pytest

from scripts import research_live_parts as V


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Two years, forty stocks; the best trend dips under its average before the last signals."""
    idx = pd.bdate_range("2000-01-03", "2003-06-30")
    rng = np.random.default_rng(5)
    r = rng.normal(0.0002, 0.01, (len(idx), 40))
    r[:, 0] += 0.003
    r[-90:-60, 0] -= 0.012
    close = pd.DataFrame(50 * np.exp(r.cumsum(axis=0)), idx, [f"S{i:02d}" for i in range(40)])
    V._D.update({"close": close, "spy": close.mean(axis=1), "sector_map": {c: f"x{c}" for c in close}, "membership": None})
    monkeypatch.setattr(V.C, "FIRST", pd.Period("2001-06", "M"))
    seen = {}
    import src.engine.backtester as B
    real = B.run_backtest.__wrapped__ if hasattr(B.run_backtest, "__wrapped__") else B.run_backtest

    def spy(*a, **k):
        seen["res"] = real(*a, **k)
        return seen["res"]
    monkeypatch.setattr(B, "run_backtest", spy)

    def go(name):
        V.run_one(name, {} if name == "L" else V.PARTS[name][1], 0, str(tmp_path))
        return seen["res"]["tradebook"]
    return go


def test_the_filters_are_really_off(runs):
    ewm = pd.DataFrame.ewm
    live, off = runs("L"), runs("noFilt")
    assert live["Reason / Signal"].str.contains("Trend Breakdown").any()
    assert not off["Reason / Signal"].str.contains("Trend Breakdown|52W High").any()
    assert len(off[off["Weight %"] > 0]) >= len(live[live["Weight %"] > 0])     # and it still buys
    assert pd.DataFrame.ewm is ewm


def test_extra_cost_lands_on_the_first_session_after_the_fill():
    net = pd.Series(0.0, pd.bdate_range("2000-01-03", periods=6))
    m = pd.DataFrame({"Period Start": [net.index[0], net.index[3]], "Turnover %": [100.0, 50.0]})
    out = V.at_cost(net, m, 40.0)
    assert out.round(6).tolist() == [0, -0.004, 0, 0, -0.002, 0]
