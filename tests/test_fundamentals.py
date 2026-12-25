"""The SEC table (scripts/sync_fundamentals.py) and its panel: what was known, when."""

import math

import numpy as np
import pandas as pd
import pytest

from scripts import fundamental_panel as FP
from scripts import research_fundamental as RF
from scripts import sync_fundamentals as SF

T = pd.Timestamp


def fact(tag, start, end, val, filed, unit="USD"):
    return (1, tag, unit, T(start) if start else pd.NaT, T(end), float(val), T(filed))


def frame(rows):
    return pd.DataFrame(rows, columns=["cik", "tag", "unit", "start", "end", "val", "filed"])


def year(y, quarters, tag="NetIncomeLoss"):
    """A filer that states three quarters and the year, never the fourth quarter."""
    ends = [f"{y}-03-31", f"{y}-06-30", f"{y}-09-30"]
    starts = [f"{y}-01-01", f"{y}-04-01", f"{y}-07-01"]
    filed = [f"{y}-05-01", f"{y}-08-01", f"{y}-11-01"]
    rows = [fact(tag, s, e, v, f) for s, e, v, f in zip(starts, ends, quarters, filed)]
    rows += [fact("Assets", None, e, 100, f) for e, f in zip(ends, filed)]
    rows += [fact(tag, f"{y}-01-01", f"{y}-12-31", sum(quarters), f"{y + 1}-02-15"),
             fact(tag, f"{y}-01-01", f"{y}-09-30", sum(quarters[:3]), f"{y}-11-01"),
             fact("Assets", None, f"{y}-12-31", 100, f"{y + 1}-02-15")]
    return rows


def test_fourth_quarter_and_twelve_months():
    c = SF.company(frame(year(2014, [1, 2, 3, 4]) + year(2015, [5, 6, 7, 9]))).set_index("filed")
    assert c.loc["2015-02-15", "ni"] == 10
    assert c.loc["2015-05-01", "ni"] == 5 + 2 + 3 + 4          # needs the fourth quarter, year less nine months
    assert c.loc["2016-02-15", "ni"] == 27
    assert c.loc["2016-02-15", "ni_1y"] == 10
    assert c.loc["2016-02-15", "dni"] == 9 - 4


def test_a_row_holds_nothing_filed_later():
    rows = year(2014, [1, 2, 3, 4]) + year(2015, [5, 6, 7, 9])
    restated = [fact("NetIncomeLoss", "2015-04-01", "2015-06-30", 60, "2016-08-01"),
                fact("Assets", None, "2015-06-30", 999, "2016-08-01")]
    a, b = SF.company(frame(rows)), SF.company(frame(rows + restated))
    pd.testing.assert_frame_equal(a, b[b["filed"] < "2016-08-01"][a.columns], check_dtype=False)


def test_a_tag_that_changes_its_name_midway():
    rows = year(2014, [1, 2, 3, 4], "Revenues") + year(2014, [1, 1, 1, 1])
    new = "RevenueFromContractWithCustomerExcludingAssessedTax"
    rows += [fact(new, "2015-01-01", "2015-03-31", 8, "2015-05-01"), fact(new, "2014-01-01", "2014-03-31", 1, "2015-05-01"),
             fact("NetIncomeLoss", "2015-01-01", "2015-03-31", 1, "2015-05-01"),
             fact("Assets", None, "2015-03-31", 100, "2015-05-01")]
    assert SF.company(frame(rows)).set_index("filed").loc["2015-05-01", "rev"] == 8 + 2 + 3 + 4


@pytest.mark.parametrize("stated, cover, before, want", [
    (708.3, 705_784_744, math.nan, 708.3e6),                   # McDonald's, tagged in millions
    (218_695, math.nan, 218_000_000, 218_695_000),
    (1.0e9, 5.0e7, 2.0e7, 1.0e9),                              # a 50-for-1 split is not a unit
    (6.6e8, 6.6e14, 6.6e8, 6.6e8),                             # the cover page is the one that is wrong
    (5.0e8, 5.1e8, math.nan, 5.0e8),
])
def test_count_of_shares(stated, cover, before, want):
    assert SF.count_of_shares(stated, cover, before) == pytest.approx(want)


def panel(shares=100.0, floats=(), closes=None, ev=(), filed="2015-02-10", gone=False):
    idx = pd.bdate_range("2014-06-02", "2015-12-31")
    px = pd.DataFrame({"A": 10.0 if closes is None else closes}, index=idx, dtype=float)
    fund = pd.DataFrame({"Symbol": ["A"], "filed": [T(filed)], "period": [T("2014-12-31")], "shares": [shares],
                         "cover_shares": [np.nan]})
    fl = pd.DataFrame(floats, columns=["Symbol", "end", "val", "filed"]).astype({"end": "datetime64[ns]",
                                                                                "filed": "datetime64[ns]"})
    e = pd.DataFrame(ev, columns=["Symbol", "Date", "Price", "Shares"]).astype({"Date": "datetime64[ns]"})
    return FP.Panel(fund, fl, px, e, pd.Series({"A": 1}), np.array([gone])), idx


def test_a_filing_counts_from_the_next_session_and_goes_stale():
    p, idx = panel()
    assert math.isnan(p.at(idx.get_loc("2015-02-10"))["cap"].iloc[0])
    assert p.at(idx.get_loc("2015-02-11"))["cap"].iloc[0] == 1000
    assert math.isnan(p.at(idx.get_loc("2015-08-03"))["cap"].iloc[0])           # 215 days after the period


def test_splits_and_spin_offs_in_the_market_value():
    # Closes are in today's shares. Two for one on 1 Apr; on 1 May a spin-off written as a split of 1.25.
    ev = [("A", "2015-04-01", 2.0, 2.0), ("A", "2015-05-01", 1.25, 1.0)]
    p, idx = panel(ev=ev)
    cap = {d: p.at(idx.get_loc(d))["cap"].iloc[0] for d in ("2015-03-02", "2015-04-02", "2015-05-04")}
    assert cap == {"2015-03-02": pytest.approx(10 * 2.5 * 100), "2015-04-02": pytest.approx(10 * 1.25 * 200),
                   "2015-05-04": pytest.approx(10 * 200)}


def test_value_is_rebuilt_only_where_the_float_exceeds_it():
    small = [("A", "2014-06-30", 900.0, "2015-02-10")]
    big = [("A", "2014-06-30", 3000.0, "2015-02-10")]
    p, idx = panel(floats=small)
    k = p.at(idx.get_loc("2015-03-02")).iloc[0]
    assert (k["cap"], k["rebuilt"]) == (1000, False)
    p, idx = panel(floats=big, closes=np.linspace(10, 20, 414))
    k = p.at(idx.get_loc("2015-03-02")).iloc[0]
    close = p.px[idx.get_loc("2015-03-02"), 0]
    assert k["rebuilt"] and k["cap"] == pytest.approx(3000 * close / p.px[idx.get_loc("2014-06-30"), 0])


def test_a_missing_consolidation_is_caught_for_names_gone_only():
    low = [("A", "2014-06-30", 5.0, "2015-02-10")]             # 1,000 by close x shares: 200 times the float
    cap = {}
    for gone in (True, False):
        p, idx = panel(floats=low, gone=gone)
        cap[gone] = p.at(idx.get_loc("2015-03-02"))["cap"].iloc[0]
    assert cap == {True: pytest.approx(5), False: 1000}


def test_a_spin_off_leaves_the_value_carried_from_the_float():
    p, idx = panel(floats=[("A", "2014-06-30", 3000.0, "2015-02-10")], ev=[("A", "2015-05-01", 2.0, 1.0)])
    was, now = (p.at(idx.get_loc(d))["cap"].iloc[0] for d in ("2015-04-30", "2015-05-01"))
    assert (was, now) == (pytest.approx(3000), pytest.approx(1500))


def test_float_dates_and_units():
    fund = pd.DataFrame({"Symbol": ["A", "A"], "filed": [T("2015-02-10"), T("2016-02-10")],
                         "period": [T("2014-12-31"), T("2015-12-31")]})
    fl = pd.DataFrame({"Symbol": "A", "end": [T("2014-12-31"), T("2015-06-30")], "val": [5.0, 5.0],
                       "filed": [T("2015-02-10"), T("2016-02-10")]})
    d = FP.float_dates(fl, fund)
    assert list(d["day"]) == [T("2014-06-30")]                 # year-end put back; the repeated figure dropped
    m = FP.float_multiples(np.array([0, 100, 200]), np.array([10.0, 11e6, 12.0]), np.ones(3), np.array([0, 100, 200]))
    assert m == pytest.approx([10, 10 ** ((1 + math.log10(12)) / 2), 12])


def test_f_score_counts_nine_points_and_skips_what_is_missing():
    good = {"ni": 10, "ni_1y": 5, "cfo": 12, "assets": 100, "assets_1y": 100, "ltd": 10, "ltd_1y": 20, "ca": 30, "cl": 10,
            "ca_1y": 20, "cl_1y": 10, "shares": 9, "shares_1y": 10, "rev": 60, "rev_1y": 50}
    k = pd.DataFrame([good, {**good, "shares_1y": np.nan, "ni": -1}], dtype=float)
    assert list(RF.f_score(k, np.array([30.0, 30.0]), np.array([20.0, 20.0]))) == [9, 6]


def test_dividends_paid_leaves_out_a_special():
    idx = pd.bdate_range("2014-01-01", periods=300)
    px = pd.DataFrame({"A": 100.0}, index=idx)
    acts = pd.DataFrame({"Date": [idx[10], idx[100], idx[200]], "Symbol": "A", "Dividend": [1.0, 50.0, 2.0], "Split": 0.0})
    d = RF.dividends_paid(px, acts)[:, 0]
    assert (d[9], d[10], d[150], d[261], d[262]) == (0, 1, 1, 3, 2)
