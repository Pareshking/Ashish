"""Faults found by working every control on the site (25 Dec 2026)."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.engine.exit_watch import read_holdings
from src.ui import holdings_store


@pytest.mark.parametrize("text, want, unread", [
    ("AAPL 230.5, MSFT@410, NVDA", [("AAPL", 230.5), ("MSFT", 410.0), ("NVDA", None)], []),
    ("NVR 7,234.56, AAPL", [("NVR", 7234.56), ("AAPL", None)], []),
    ("AAPL MSFT 410 NVDA", [("AAPL", None), ("MSFT", 410.0), ("NVDA", None)], []),
    ("AAPL $230.5; brk.b @ $480\nV", [("AAPL", 230.5), ("BRK-B", 480.0), ("V", None)], []),
    ("AAPL, NVDA 1e3, MSFT -5, $$$bad", [("AAPL", None)], ["NVDA 1e3", "MSFT -5", "$$$bad"]),
    ("", [], []),
])
def test_holdings_are_read_or_reported(text, want, unread):
    assert read_holdings(text) == (want, unread)


def test_a_price_is_stored_whole():
    items = [("NVR", 12345.678), ("BRK-A", 1234567.5), ("V", None)]
    assert read_holdings(holdings_store.to_text(items)) == (items, [])


def _editor():
    import streamlit as st

    from src.ui.views.actions_view import _edit_holdings

    if st.toggle("mine", value=True, key="mine"):
        _edit_holdings()


def test_the_holdings_box_is_refilled_and_unreadable_text_saves_nothing():
    at = AppTest.from_function(_editor).run()
    at.text_input(key="xw_text").set_value("AAPL 230.5, NVDA").run()
    at.button(key="xw_save").click().run()
    saved = "AAPL@230.5,NVDA"
    assert at.session_state["hl_text"] == saved
    at.toggle(key="mine").set_value(False).run()
    at.toggle(key="mine").set_value(True).run()
    assert at.text_input(key="xw_text").value == "AAPL@230.5, NVDA"
    at.text_input(key="xw_text").set_value("AAPL -5").run()
    at.button(key="xw_save").click().run()
    assert at.session_state["hl_text"] == saved
    assert at.text_input(key="xw_text").value == "AAPL -5"


def test_another_indexs_stocks_do_not_reach_the_record(monkeypatch):
    from src.engine import model_record as mr

    seen = {}
    monkeypatch.setattr(mr, "run_backtest", lambda key, prices, **k: seen.update(cols=list(prices)) or {})
    days = pd.bdate_range("2024-01-02", "2026-03-31")
    frame = pd.DataFrame({s: 100.0 for s in ("AAPL", "NOTANSP500STOCK", "MSFT")}, index=days)
    mr.record_run_uncached(frame, None)
    assert "NOTANSP500STOCK" not in seen["cols"] and {"AAPL", "MSFT"} <= set(seen["cols"])


def test_the_sp500_list_is_in_force_on_the_months_last_session():
    """A list stamped Saturday the 30th was not read on Friday the 29th."""
    from src.core import market_time as mt
    from src.engine import index_universe as iu
    from src.engine import membership as mem

    h = iu.index_history("sp500")
    # The frozen record months keep the lists they were ranked on.
    frozen = {pd.Period(m, "M") for m in ("2026-02", "2026-05", "2026-10")}
    for month in pd.period_range("2010-01", "2026-11", freq="M"):
        day = end = month.end_time.normalize()
        while not mt.is_session(day.date()):
            day -= pd.Timedelta(days=1)
        assert (mem.members_on(h, day, canonical=True) == mem.members_on(h, end, canonical=True)) == (month not in frozen), month


def test_companies_filed_under_one_ticker_are_both_members():
    from src.engine import index_universe as iu
    from src.engine import membership as mem

    h = iu.index_history("sp500")
    pair = {"AGN", "AGN-201503", "CB", "CB-201601", "JCI", "JCI-201609"}
    assert mem.members_on(h, "2012-06-29", canonical=True) >= pair
    assert mem.members_on(h, "2010-06-30", canonical=True) & pair == {"AGN", "AGN-201503", "CB-201601", "JCI-201609"}
    assert mem.members_on(h, "2016-09-30", canonical=True) & pair == {"AGN", "CB", "JCI"}
    assert len(mem.members_on(h, "2012-06-29")) == 500


def test_a_rotation_tail_ends_today_without_repeating_it():
    import numpy as np

    from src.ui.views.rrg_view import compute_rrg_data

    rng = np.random.default_rng(3)
    days = pd.bdate_range("2025-01-02", periods=300)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 6)), axis=0)), index=days, columns=list("ABCDEF"))
    ranks = pd.DataFrame({"Symbol": list("ABCDEF"), "Industry": ["X", "X", "Y", "Y", "Z", "Z"]})
    d = compute_rrg_data("tail", px, ranks, tail_weeks=6, timeframe="Daily candle")
    for r in d.itertuples():
        assert len(r.Trail_R) == 7                      # six steps
        assert r.Trail_R[-1] == r.RS_Ratio
        assert (r.Trail_R[-1], r.Trail_M[-1]) != (r.Trail_R[-2], r.Trail_M[-2])
