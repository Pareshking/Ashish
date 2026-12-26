"""The J6 forward shadow (scripts/update_shadow_j6.py)."""

import numpy as np
import pandas as pd

from scripts import update_shadow_j6 as u


def _world(end):
    idx = pd.bdate_range("2024-01-01", end)
    rng = np.random.default_rng(2)
    cols = [f"S{i:02d}" for i in range(40)]
    close = pd.DataFrame(50 * np.exp(rng.normal(0.0004, 0.02, (len(idx), 40)).cumsum(axis=0)), idx, cols)
    return close, {"baseline": {"date": "2023-12-29", "symbols": cols}, "changes": [], "aliases": {}}


def test_a_month_already_closed_does_not_move_when_later_prices_arrive():
    close, mem = _world("2025-12-31")
    first = pd.Period("2025-06", "M")
    a = u.j6_returns(close, mem, first, 10.0)
    b = u.j6_returns(close.loc[:"2025-10-31"], mem, first, 10.0)
    assert a.index[0] == first and b.index[-1] == pd.Period("2025-10", "M")
    assert np.allclose(a.loc[:b.index[-1]], b)


def test_the_unfinished_month_gives_no_signal():
    close, mem = _world("2025-12-17")                       # the last row is not a month-end, nor tradable
    b = u.j6_returns(close, mem, pd.Period("2025-06", "M"), 10.0)
    assert b.index[-1] == pd.Period("2025-12", "M")


def test_a_book_of_one_rising_stock_a_tenth_earns_its_return():
    idx = pd.bdate_range("2024-01-01", "2025-12-31")
    cols = [f"S{i:02d}" for i in range(10)]
    close = pd.DataFrame(100.0, idx, cols)
    close["S03"] = 100 * 1.001 ** np.arange(len(idx))
    mem = {"baseline": {"date": "2023-12-29", "symbols": cols}, "changes": [], "aliases": {}}
    r = u.j6_returns(close, mem, pd.Period("2025-06", "M"), 0.0)
    n = idx.to_period("M").value_counts()
    assert np.allclose(r, [1.001 ** n[m] - 1 for m in r.index])
