"""Rules M (smallest buy) and G (gap): docs/MOMENTUM_PREREG.md stage 9."""
import numpy as np
import pandas as pd
import pytest

from src.engine.actions import plan_rebalance
from src.engine.backtester import GAP_HOLD_FROM, _fixed_buys, run_backtest
from src.engine.exit_watch import UNKNOWN, unranked
from src.engine.track_record import TRACK_RECORD_CONFIG, config_for_month


def _target(names):
    return pd.Series(1.0 / len(names), index=names)


def test_a_buy_its_sector_has_no_room_for_is_not_made():
    standing = pd.Series({"T1": 0.25, "T2": 0.15, "O": 0.10})
    names = ["T1", "T2", "O", "T3", "B"]
    sec = {"T1": "Tech", "T2": "Tech", "T3": "Tech", "O": "X", "B": "Y"}
    old = _fixed_buys(_target(names), standing, ["T1", "T2", "O"], 0.25, 0.05, sec, 0.40)
    new = _fixed_buys(_target(names), standing, ["T1", "T2", "O"], 0.25, 0.05, sec, 0.40, 0.01)
    assert old["T3"] == 0 and "T3" not in new.index
    pd.testing.assert_series_equal(new, old.drop("T3"), check_names=False)
    assert new.attrs["cash"] == pytest.approx(old.attrs["cash"])


def test_short_of_cash_the_best_ranked_buys_are_made():
    standing = pd.Series({"K": 0.98})
    new = _fixed_buys(_target(["K", "A", "B", "C"]), standing, ["K"], 1.0, 0.05, min_buy=0.01)
    assert list(new.index) == ["K", "A", "B"]
    assert new["A"] == new["B"] == pytest.approx(0.01)
    none = _fixed_buys(_target(["K", "A"]), pd.Series({"K": 0.995}), ["K"], 1.0, 0.05, min_buy=0.01)
    assert list(none.index) == ["K"] and none.attrs["cash"] == pytest.approx(0.005)


def test_the_actions_plan_leaves_the_same_buy_out():
    df = pd.DataFrame({"Symbol": list("KAB"), "Rank": [1, 2, 3], "Above 50 EMA": True, "Near 52W High": True})
    kw = dict(top_n=3, buffer_n=6, standing=pd.Series({"K": 0.985}), hold_cap=1.0, buy_weight=0.05)
    assert plan_rebalance(df, ["K"], **kw).buys == ["A", "B"]
    plan = plan_rebalance(df, ["K"], **kw, min_buy=0.01)
    assert plan.buys == ["A"] and list(plan.weights.index) == ["K", "A"]


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2022-01-03", "2024-06-14")
    drift = np.linspace(0.0014, -0.0004, 12)
    p = 100 * np.exp(np.cumsum(rng.normal(drift, 0.008, (len(idx), 12)), axis=0))
    return pd.DataFrame(p, index=idx, columns=[f"S{i}" for i in range(12)])


def _run(prices, gap):
    return run_backtest(f"gap{pd.util.hash_pandas_object(prices).sum()}", prices, top_n=3, buffer_n=6, ema_period=50, high_pct=0.8, backtest_months=8,
                        stateful_history=False, _actions=[], pinned_from=None, gap_hold_from=gap)


def _sold(res):
    t = res["tradebook"]
    t = t[t["Action"].str.contains("SELL|SOLD")]
    return set(zip(pd.to_datetime(t["Period Start"]), t["Symbol"]))


def _held_through(prices):
    """A stock held over the end of March 2024, and that signal date."""
    t = _run(prices, None)["tradebook"]
    fill = prices.index[prices.index.searchsorted(pd.Timestamp("2024-04-01"))]
    t = t[(pd.to_datetime(t["Period Start"]) == fill) & t["Action"].str.contains("HOLD")]
    return t["Symbol"].iloc[0], fill, prices.index[prices.index.get_loc(fill) - 1]


def test_a_short_gap_does_not_sell_a_holding_and_a_long_one_does(prices):
    sym, fill, signal = _held_through(prices)
    i = prices.index.get_loc(signal)
    short, long = prices.copy(), prices.copy()
    short.iloc[i - 1:i + 1, short.columns.get_loc(sym)] = np.nan
    long.iloc[i - 7:i + 3, long.columns.get_loc(sym)] = np.nan
    assert (fill, sym) in _sold(_run(short, None)), "the old rule sells on a gap"
    assert (fill, sym) not in _sold(_run(short, "2000-01-01"))
    assert (fill, sym) in _sold(_run(long, "2000-01-01"))
    assert _sold(_run(short, "2099-01-01")) == _sold(_run(short, None)), "not before its date"


def test_the_current_books_rebalance_keeps_it_too(prices):
    p = prices.loc[:"2024-06-05"].copy()
    book = _run(p, None)["live_book"]["Symbol"]
    signal = p.index[p.index < "2024-06-01"][-1]
    p.loc[signal, book.iloc[0]] = np.nan
    assert book.iloc[0] not in set(_run(p, None)["live_book"]["Symbol"])
    assert book.iloc[0] in set(_run(p, "2000-01-01")["live_book"]["Symbol"])


def test_a_gap_is_told_as_the_rule_treats_it(prices):
    p = prices.copy()
    p.iloc[-2:, 0] = np.nan
    status, why = unranked("S0", p)
    assert status == UNKNOWN and "judged on that close" in why and "more than 5 sessions" in why


def test_the_rules_start_on_31_december():
    dec, jan = config_for_month(TRACK_RECORD_CONFIG, "2026-12"), config_for_month(TRACK_RECORD_CONFIG, "2027-01")
    for k in ("min_buy", "min_buy_from", "gap_hold_from"):
        assert k not in dec and k in jan
    assert TRACK_RECORD_CONFIG["gap_hold_from"] == TRACK_RECORD_CONFIG["min_buy_from"] == GAP_HOLD_FROM
