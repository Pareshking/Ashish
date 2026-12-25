"""A ticker that changed hands is priced as the company that was in the index."""

import datetime as dt

from src.engine import index_universe as iu
from src.engine.membership import members_on


def test_bbt_and_ingersoll_rand_are_the_companies_of_their_day():
    h = iu.index_history("sp500")

    def on(d):
        return members_on(h, d, canonical=True)
    a = on(dt.date(2015, 6, 30))
    assert {"TFC", "TT"} <= a and not {"BBT", "IR"} & a      # BB&T, Ingersoll-Rand plc
    b = on(dt.date(2026, 11, 30))
    assert {"TFC", "TT", "IR"} <= b and "BBT" not in b       # Truist, Trane, today's Ingersoll Rand
    assert len(a) in range(495, 510)


def test_dow_chemical_is_not_priced_as_dupont():
    h = iu.index_history("sp500")
    a = members_on(h, dt.date(2015, 6, 30), canonical=True)
    assert {"DD", "DD-201708"} <= a and "DOW" not in a       # DD holds Dow Chemical's prices; DuPont has none
    b = members_on(h, dt.date(2019, 6, 28), canonical=True)
    assert {"DD", "DOW"} <= b and "DD-201708" not in b
