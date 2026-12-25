"""The ranking is scored among the ranked universe's own stocks.

price_source's adjusted close also carries former members of the main index,
for the backtest. Counted in, they moved 204 of 502 ranks on 24 Dec 2026, took
a halted member out of the table, and let a half-published session be ranked.
"""
import numpy as np
import pandas as pd
import pytest

from src.engine import pipeline

DAYS = pd.bdate_range("2024-06-03", periods=420)
MEMBERS = [f"M{i:02d}" for i in range(40)]
WEIGHTS = (0.1, 0.3, 0.3, 0.2, 0.1)


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(7)
    names = MEMBERS + [f"OLD{i}" for i in range(20)]
    drift = np.r_[np.linspace(-0.001, 0.0015, 40), np.full(20, -0.004)]
    full = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(drift, 0.015, (len(DAYS), 60)), axis=0)),
                        index=DAYS, columns=names)
    full.iloc[200:, 50:] = np.nan      # ten former members long gone
    return full, full[MEMBERS]


def _rank(adj, close):
    info = pd.DataFrame({"Symbol": MEMBERS, "Company Name": MEMBERS, "Industry": "X", "Indices": "SP500"})
    caps = pd.Series(1e10, index=MEMBERS)
    vol = pd.DataFrame(1e6, index=close.index, columns=close.columns)
    calc = pipeline.build_engine(adj, close, close, close, vol, info, caps)
    calc, table = pipeline.rank_with_weights(calc, WEIGHTS, info, caps, close, close)
    return calc, table.set_index("Symbol")


def test_former_members_do_not_move_a_score(frames):
    full, members = frames
    _, with_old = _rank(full, members)
    _, alone = _rank(members, members)
    pd.testing.assert_series_equal(with_old["Score"], alone["Score"])
    assert set(with_old.index) == set(MEMBERS)


def test_a_halted_member_is_carried_not_dropped(frames):
    full, members = (f.copy() for f in frames)
    full.loc[DAYS[-1], "M05"] = members.loc[DAYS[-1], "M05"] = np.nan
    calc, table = _rank(full, members)
    assert calc.carried_symbols == ["M05"]
    assert "M05" in table.index and len(table) == len(MEMBERS)


def test_a_half_published_session_is_not_ranked(frames):
    full, members = (f.copy() for f in frames)
    # A former member stopped trading last week, and half the members have not
    # printed today.
    full.iloc[-4:, full.columns.get_loc("OLD0")] = np.nan
    for f in (full, members):
        f.loc[DAYS[-1], MEMBERS[:20]] = np.nan
    calc, table = _rank(full, members)
    assert calc.prices.index[-1] == DAYS[-2]
    assert len(table) == len(MEMBERS)
