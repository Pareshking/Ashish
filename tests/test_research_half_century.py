"""Stage 13's targets (scripts/research_half_century.py) on made-up companies."""

import numpy as np
import pandas as pd
import pytest

from scripts import research_half_century as C
from scripts import research_prereg as R

COLS = [f"S{i:03d}" for i in range(220)]


def signals(close):
    idx = close.index
    ff3_d = pd.DataFrame({"RF": 0.0001}, idx)
    months = pd.period_range(idx[0], idx[-1], freq="M")
    rng = np.random.default_rng(1)
    ff3_m = pd.DataFrame(rng.normal(0, 0.03, (len(months), 4)), months, ["Mkt-RF", "SMB", "HML", "RF"])
    s = C.Signals({"close": close, "split_close": close, "volume": close * 0 + 1, "spy": close.mean(axis=1),
                   "membership": None, "sector_map": {}}, {"ff3_d": ff3_d, "ff3_m": ff3_m}, 0)
    s.member = np.ones(close.shape, bool)
    s.month_ret = C.month_returns(s.px, idx)
    return s


@pytest.fixture(scope="module")
def close():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2000-01-03", periods=1150)
    r = rng.normal(0.0003, rng.uniform(0.008, 0.03, len(COLS)), (len(idx), len(COLS)))
    return pd.DataFrame(50 * np.exp(r.cumsum(axis=0)), idx, COLS)


@pytest.mark.parametrize("name", [*C.STRATEGIES, "EW"])
def test_targets_are_whole_and_read_nothing_after_the_signal(name, close):
    i = int(R.signal_rows(close.index, 0).iloc[-3])            # a real signal day
    later = close.copy()
    later.iloc[i + 1:] *= np.random.default_rng(9).uniform(0.5, 2, later.iloc[i + 1:].shape)
    held = np.zeros(len(COLS))
    a, b = getattr(signals(close), name)(i, held), getattr(signals(later), name)(i, held)
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.sum() <= 1 + 1e-9
    if name not in ("CL", "DM", "FT", "BSC"):
        assert a.sum() == pytest.approx(1)


def test_membership_table_is_half_open():
    idx = pd.bdate_range("2000-01-03", periods=5)
    iv = pd.DataFrame({"ticker": ["A", "B"], "start": pd.to_datetime(["1990-01-01", "2000-01-05"]),
                       "end": pd.to_datetime(["2000-01-05", None])})
    t = C.member_table(iv, idx, pd.Index(["A", "B"]))
    assert t.tolist() == [[True, False], [True, False], [False, True], [False, True], [False, True]]


def test_draws_repeat_the_plain_return_when_every_day_is_alike():
    x = pd.DataFrame(0.001, pd.bdate_range("2000-01-03", periods=600), pd.MultiIndex.from_product([["A"], R.OFFSETS]))
    s, boot = C.stats(x, pd.Series(0.0, x.index), draws=5)
    assert np.allclose(boot["A"], s.loc["A", "cagr"])
