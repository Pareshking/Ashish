"""A stock whose price an agreed cash takeover holds in place is neither bought nor
kept, from the 31 Dec 2026 signal (AES sat in the book until its $15.00 buyout closed)."""
import numpy as np
import pandas as pd
import pytest

from src.engine import filters
from src.engine.backtester import run_backtest
from src.engine.exit_watch import SELL, assess, qualified_ranks
from src.engine.track_record import TRACK_RECORD_CONFIG, config_for_month
from src.ui.components import passes_filters

DAYS = pd.bdate_range("2025-01-02", periods=420)


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(3)
    frame = {f"S{i}": 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(DAYS)))) for i in range(12)}
    deal = 100 * np.exp(np.cumsum(rng.normal(0.0010, 0.012, len(DAYS))))
    deal[-120:] = deal[-121] * (1 + 0.0004 * np.arange(1, 121))     # drifts up to its cash price
    return pd.DataFrame({**frame, "DEAL": deal}, index=DAYS)


def test_only_the_deal_stock_is_pinned(prices):
    row = filters.pinned_by_deal(prices).iloc[-1]
    assert row[row].index.tolist() == ["DEAL"]


def test_a_quiet_ordinary_stock_and_a_short_history_are_not_pinned():
    rng = np.random.default_rng(1)
    quiet = pd.DataFrame({"Q": 100 * np.exp(np.cumsum(rng.normal(0, 0.10 / np.sqrt(252), 300)))})
    assert not filters.pinned_by_deal(quiet).to_numpy().any()
    assert not filters.pinned_by_deal(pd.DataFrame({"N": np.full(30, 15.0)})).to_numpy().any()


def _run(prices, pinned_from):
    return run_backtest("deal", prices, top_n=3, buffer_n=6, rebal_freq=21, ema_period=50, high_pct=0.8,
                        backtest_months=8, stateful_history=False, _actions=[], pinned_from=pinned_from)


def test_the_book_sells_and_does_not_buy_it_only_from_the_rules_date(prices):
    def held(res):
        tb = res["tradebook"]
        rows = tb[(tb["Symbol"] == "DEAL") & tb["Action"].str.contains("BUY|HOLD", na=False)]
        return pd.to_datetime(rows["Period Start"])

    off, late = _run(prices, None), _run(prices, "2099-01-01")
    assert len(held(off)), "the case must be one the old rules hold"
    pd.testing.assert_series_equal(off["equity_curve"], late["equity_curve"])
    start = held(off).iloc[-1] - pd.Timedelta(days=1)
    on = _run(prices, str(start.date()))
    assert (held(on) < start).all() and len(held(on)) < len(held(off))


def test_every_page_leaves_it_out_and_says_why():
    df = pd.DataFrame({"Symbol": ["DEAL", "A"], "Rank": [1, 2], "Above 50 EMA": [True, True],
                       "Near 52W High": [True, True], "Deal Pinned": [True, False],
                       "% 50 EMA": [1.0, 9.0], "% High": [0.0, 0.0], "Industry": ["X", "X"]})
    assert qualified_ranks(df).to_dict() == {"A": 1}
    assert passes_filters(df).tolist() == [False, True]
    row = assess(df, ["DEAL", "A"]).set_index("Symbol").loc["DEAL"]
    assert row["status"] == SELL and "takeover" in row["why"]


def test_frozen_months_keep_their_configuration():
    assert TRACK_RECORD_CONFIG["pinned_from"] == filters.PINNED_FROM
    assert "pinned_from" not in config_for_month(TRACK_RECORD_CONFIG, "2026-12")
    assert "pinned_from" in config_for_month(TRACK_RECORD_CONFIG, "2027-01")
