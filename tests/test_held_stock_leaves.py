"""A held stock the ranking does not list is said to be what it is.

On 25 Dec 2026 Actions read "Not ranked: AES (last price 4 Dec)". AES had been
bought for $15.00 a share in cash on 2 Dec; the page could not say so, and
Sell 4 + Hold 15 left the twentieth holding uncounted.
"""
import numpy as np
import pandas as pd
import pytest

from scripts import check_held_stocks as chs
from src.engine import exit_watch as xw
from src.engine.actions import plan_rebalance
from src.engine.backtester import _index_mask, price_ended
from src.loaders import delistings, price_source, price_store as ps
from src.ui.views import actions_view, dashboard_view

DAYS = pd.bdate_range("2026-10-01", "2026-12-24")
AS_OF = DAYS[-1]
MEMBERS = {"index": "sp500", "baseline": {"date": "2026-01-01", "symbols": [
    *[f"S{i}" for i in range(1, 41)], "CASHED", "LEFT", "GONE", "GAP", "NEW"]},
    "changes": [{"date": "2026-12-08", "added": [], "removed": ["CASHED"]},
                {"date": "2026-12-21", "added": [], "removed": ["LEFT"]}]}


def _csv(path, rows):
    pd.DataFrame(rows, columns=delistings.COLUMNS).to_csv(path, index=False)
    return path


@pytest.fixture
def cashed(tmp_path, monkeypatch):
    p = _csv(tmp_path / "delistings.csv", [
        ("CASHED", "2026-12-01", "2026-12-02", 15.0, "Bought for cash", "an 8-K", "2026-12-25")])
    monkeypatch.setattr(delistings, "DELISTINGS_FILE", p)
    return p


def _prices():
    px = pd.DataFrame(100.0, index=DAYS, columns=MEMBERS["baseline"]["symbols"])
    px["CASHED"] = 15.04
    px.loc[px.index > "2026-12-04", "CASHED"] = np.nan      # Yahoo's invented rows end on the 4th
    px.loc[px.index > "2026-12-10", "GONE"] = np.nan
    px.loc[px.index > DAYS[-3], "GAP"] = np.nan
    px.loc[px.index < DAYS[-30], "NEW"] = np.nan
    return px


def _rank_df():
    return pd.DataFrame([{"Symbol": f"S{i}", "Rank": i, "Above 50 EMA": i != 5, "Near 52W High": True,
                          "% 50 EMA": -1.0 if i == 5 else 30.0, "% High": 0.0, "CMP": 100.0,
                          "Industry": f"X{i % 8}"} for i in range(1, 41)])


# ── the file and its reader ──────────────────────────────────────────────────
def test_the_cash_is_the_last_price_and_the_invented_rows_go(cashed):
    out = delistings.apply(_prices())["CASHED"]
    assert out.loc["2026-12-01"] == 15.04 and out.loc["2026-12-02"] == 15.0
    assert out.loc["2026-12-03":].isna().all()
    assert out.ffill().iloc[-1] == 15.0


def test_no_file_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(delistings, "DELISTINGS_FILE", tmp_path / "none.csv")
    px = _prices()
    pd.testing.assert_frame_equal(delistings.apply(px), px)
    assert delistings.closed_by(AS_OF) == set() and delistings.terms("CASHED") is None


def test_without_cash_terms_the_last_trade_stands(tmp_path):
    p = _csv(tmp_path / "d.csv", [("CASHED", "2026-12-01", "", "", "Delisted", "a Form 25", "2026-12-25")])
    out = delistings.apply(_prices(), p)["CASHED"]
    assert out.ffill().iloc[-1] == 15.04 and out.last_valid_index() == pd.Timestamp("2026-12-01")


def test_a_row_without_evidence_is_refused(tmp_path):
    with pytest.raises(ValueError, match="CASHED"):
        delistings.read(_csv(tmp_path / "d.csv", [("CASHED", "2026-12-01", "2026-12-02", 15, "", "", "")]))


def test_the_committed_file_reads_and_holds_aes():
    t = delistings.terms("AES", "2026-12-24")
    assert t["CashPerShare"] == 15.0 and t["Closed"] == pd.Timestamp("2026-12-02")
    assert delistings.terms("AES", "2026-12-01") is None, "not before it closed"


def test_the_store_serves_the_cash_and_the_ranking_drops_the_stock(cashed, tmp_path, monkeypatch):
    days = pd.bdate_range("2024-10-01", "2026-12-04")
    rows = [pd.DataFrame({"Date": days, "Symbol": s, "High": 15.0, "Low": 15.0, "Close": 15.04, "Volume": 1})
            for s in ("LIVE", "CASHED")]
    ps.store(pd.concat(rows), pd.Timestamp("2026-12-05"), str(tmp_path / "p"))
    monkeypatch.setattr(ps, "read_actions", lambda *a, **k: pd.DataFrame(columns=ps.ACTION_COLS))
    frames, deep = price_source.load(["LIVE", "CASHED"], prices_dir=str(tmp_path / "p"))
    assert list(frames.close.columns) == ["LIVE"], "two sessions after it closed, not after five"
    assert deep["CASHED"].dropna().iloc[-1] == 15.0


def test_a_closed_stock_is_not_bought_while_our_list_still_has_it(cashed):
    cols = pd.Index(["S1", "CASHED"])
    assert _index_mask(MEMBERS, cols, pd.Timestamp("2026-12-01")).tolist() == [True, True]
    assert _index_mask(MEMBERS, cols, pd.Timestamp("2026-12-02")).tolist() == [True, False]


def test_price_ended_knows_at_once_with_a_row_and_waits_without(cashed):
    px = delistings.apply(_prices())
    i = px.index.get_loc(pd.Timestamp("2026-12-03"))
    assert price_ended(px, "CASHED", i) == pd.Timestamp("2026-12-02")
    assert price_ended(px, "GAP", len(px) - 1) is None
    assert price_ended(px, "GONE", len(px) - 1) == pd.Timestamp("2026-12-10")


# ── what each holding is said to be ──────────────────────────────────────────
HELD = ["S1", "S2", "S5", "CASHED", "LEFT", "GONE", "GAP", "NEW", "NEVER"]


def _assess(held=HELD):
    px = delistings.apply(_prices())
    return xw.assess(_rank_df(), held, xw.Rules(), prices=px, membership=MEMBERS)


def test_each_case_is_told_apart(cashed):
    a = _assess().set_index("Symbol")
    assert a["status"].to_dict() == {
        "S1": "clear", "S2": "clear", "S5": "sell", "CASHED": "leaving", "LEFT": "sell",
        "GONE": "leaving", "GAP": "unknown", "NEW": "unknown", "NEVER": "unknown"}
    assert a.loc["CASHED", "why"] == "bought out for $15.00 a share in cash on 2 Dec; held as cash since"
    assert a.loc["LEFT", "why"] == "no longer in the S&P 500 (off our list since 21 Dec)"
    assert a.loc["GONE", "why"].startswith("no price since 10 Dec: bought out, delisted, or missing from our data")
    assert a.loc["GAP", "why"].startswith("no price since 22 Dec: judged on that close at the check")
    assert a.loc["NEW", "why"] == "too little price history to rank (30 sessions)"
    assert a.loc["NEVER", "why"] == "not in the S&P 500, so the strategy does not rank it"


def test_a_gap_is_not_read_as_a_broken_rule(cashed):
    """The ranking still lists a stock with a missing close, with its EMA flag False."""
    r = pd.concat([_rank_df(), pd.DataFrame([{"Symbol": "GAP", "Rank": 41, "Above 50 EMA": False,
                                             "Near 52W High": False, "Industry": "X"}])])
    a = xw.assess(r, ["GAP"], xw.Rules(), prices=_prices(), membership=MEMBERS)
    assert a.iloc[0]["status"] == xw.UNKNOWN


def test_off_the_index_and_no_longer_priced_is_still_a_sale(cashed):
    px = _prices()
    px.loc[px.index > DAYS[-3], "LEFT"] = np.nan
    status, why = xw.unranked("LEFT", px, MEMBERS)
    assert status == xw.SELL and why.endswith("no price since 22 Dec")


def test_the_counts_are_the_whole_book_and_buys_fill_what_is_freed(cashed):
    a = _assess()
    p = plan_rebalance(_rank_df(), HELD, top_n=len(HELD), stock_cap=0.2, sector_cap=1.0, assessed=a)
    assert set(p.sells) == {"S5", "LEFT"} and set(p.leaving) == {"CASHED", "GONE"}
    assert set(p.holds) == {"S1", "S2"} and set(p.not_judged) == {"GAP", "NEW", "NEVER"}
    assert len(p.sells) + len(p.leaving) + len(p.holds) + len(p.not_judged) == len(HELD)
    assert len(p.buys) == len(p.sells) + len(p.leaving)
    assert not set(p.buys + p.next_in_line) & set(HELD)


def test_without_the_assessment_the_plan_is_as_before():
    p = plan_rebalance(_rank_df(), ["S1", "NEVER"], top_n=5, stock_cap=0.2, sector_cap=1.0)
    assert p.holds == ["S1"] and p.leaving == p.not_judged == p.sells == [] and len(p.buys) == 4


# ── the pages ────────────────────────────────────────────────────────────────
def test_the_pages_say_it(cashed):
    a = _assess()
    out = actions_view.sells_html(a, ["CASHED", "LEFT"], {}, lambda s: "", verb="Leaving")
    assert "<b>Leaving</b> · bought out for $15.00 a share in cash on 2 Dec" in out and "nan" not in out
    rows = actions_view.rows_html(a[a["status"] == xw.UNKNOWN], {}, xw.Rules())
    assert "Not judged" in rows and "No price since 22 Dec" in rows and "Not ranked" not in rows
    risk = dashboard_view._at_risk_html(a, xw.Rules())
    assert risk.index("CASHED") < risk.index("S1") and "bought out for $15.00" in risk and "nan" not in risk
    _, sub = dashboard_view.headline_parts(0.01, 0.01, 0, 4, AS_OF, ["CASHED"])
    assert "4 holdings would be sold" in sub and "CASHED is leaving without a sale" in sub


def test_my_holdings_values_a_bought_out_stock_at_the_cash(cashed, monkeypatch):
    monkeypatch.setattr(actions_view.holdings_store, "items", lambda: [("CASHED", 12.0), ("S1", 80.0), ("NEVER", 5.0)])
    held, since, _ = actions_view._my_holdings(_rank_df(), delistings.apply(_prices()))
    assert held == ["CASHED", "S1", "NEVER"]
    assert since == {"CASHED": pytest.approx(0.25), "S1": pytest.approx(0.25)}


def test_portfolio_counts_it_as_cash_not_a_sector():
    from src.ui.views.portfolio_view import ENDED_LABEL, build_portfolio_tracker

    book = pd.DataFrame({"Symbol": ["CASHED", "S1"], "Entry Date": [DAYS[0]] * 2, "Entry Price": [14.0, 90.0],
                         "Price Now": [15.0, 100.0], "Weight %": [50.0, 50.0],
                         "Price Ended": [pd.Timestamp("2026-12-02"), pd.NaT]})
    t = build_portfolio_tracker(book, _rank_df(), 1e6).set_index("Symbol")
    assert t.loc["CASHED", "Sector / Industry"] == ENDED_LABEL and t.loc["S1", "Sector / Industry"] == "X1"


# ── the nightly check ────────────────────────────────────────────────────────
def _check(px, vol=None, path=None, held=("CASHED", "S1")):
    if vol is None:
        vol = pd.DataFrame(1e6 * (1 + np.arange(len(px)))[:, None] * np.ones(px.shape), px.index, px.columns)
    return chs.findings(held, px, vol, MEMBERS, path)


def test_the_nightly_check_asks_for_a_row_and_is_quiet_once_it_is_there(cashed, tmp_path):
    none = tmp_path / "none.csv"
    found = _check(_prices(), path=none)
    assert [lv for lv, _ in found] == ["warning", "notice"]
    assert "CASHED is held and has had no close for 14 sessions" in found[0][1]
    assert _check(_prices(), path=cashed) == []


def test_the_nightly_check_sees_an_invented_row_the_first_night(tmp_path):
    px = _prices().loc[:"2026-12-03"]
    vol = pd.DataFrame(5e6, px.index, px.columns)
    vol["S1"] = np.arange(len(px)) * 1e5 + 1e6
    vol.loc["2026-12-03", "CASHED"] = 5_000_400
    found = _check(px, vol, tmp_path / "none.csv")
    assert len(found) == 1 and "repeats the session before" in found[0][1]


def test_one_missing_session_is_not_an_alarm(tmp_path):
    px = _prices().loc[:"2026-12-07"]      # CASHED's last row is the 4th
    assert _check(px, path=tmp_path / "none.csv") == []


def test_stocks_that_just_left_the_list_still_need_prices(cashed):
    assert delistings.recent_leavers(MEMBERS, AS_OF) == ["LEFT"]
    assert delistings.recent_leavers(MEMBERS, "2027-03-01") == []
