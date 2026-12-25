"""Defects found in the portfolio and backtest engine on 25 Dec 2026, one test each."""
import numpy as np
import pandas as pd
import pytest

from scripts.update_shadow_s2 import settle
from src.engine import book_risk
from src.engine import parameter_sweep as sweep
from src.engine.actions import fixed_buy_weight, standing_weights
from src.engine.backtester import SAME_COMPANY, _exit_reason, _same_company, run_backtest
from src.engine.exit_watch import parse_holdings
from src.engine.track_record import summary_stats


def _run(px, tag, **kw):
    args = dict(top_n=4, rebal_freq=21, ema_period=20, high_pct=0.0, stock_cap=0.25, sector_cap=1.0,
                cost_bps=30.0, buffer_n=6, stateful_history=True, history_start=pd.Timestamp("2026-01-01"),
                backtest_months=9)
    return run_backtest(tag, px, **{**args, **kw})


def _prices(end="2026-09-10", cols=12, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", end)
    return pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0008, 0.015, (len(idx), cols)), axis=0)),
                        index=idx, columns=[f"S{i}" for i in range(cols)])


# ── share lines of one company ───────────────────────────────────────────────
def test_lines_that_left_the_index_still_take_one_slot():
    """DISCA and DISCK were both held Feb-Apr 2021: only today's lines were joined."""
    assert SAME_COMPANY["DISCA"] == SAME_COMPANY["DISCK"]


def test_one_name_on_two_companies_in_the_old_lists_does_not_join_them():
    for a, b in (("BKU", "BL"), ("DOC", "PEAK")):
        assert a not in SAME_COMPANY or SAME_COMPANY[a] != SAME_COMPANY.get(b)


def test_only_names_that_state_a_class_are_joined(tmp_path):
    pd.DataFrame({"Yahoo": ["GOOG", "GOOGL"], "Company": ["Alphabet Inc. (Class C)", "Alphabet Inc. (Class A)"]}
                 ).to_csv(tmp_path / "universe.csv", index=False)
    pd.DataFrame({"Date": ["2021-01-31"] * 4, "Yahoo": ["XA", "XB", "Y1", "Y2"],
                  "Company": ["X Corp (Class A)", "X Corp (Class B)", "Y Corp", "Y Corp"]}
                 ).to_csv(tmp_path / "membership_monthly.csv", index=False)
    same = _same_company(tmp_path)
    assert same["XA"] == same["XB"] and same["GOOG"] == same["GOOGL"] and "Y1" not in same


# ── a stock that stopped trading ─────────────────────────────────────────────
def test_a_stock_with_no_price_is_not_said_to_have_broken_its_trend():
    """NLSN: last price 10 Oct 2022, sold 1 Nov as "Trend Breakdown"."""
    off = pd.Series({"NLSN": False})
    assert _exit_reason("NLSN", pd.Series(dtype=float), off, off, 50, 0.8, 40,
                        no_price_since=pd.Timestamp("2022-10-10")) == "No price since 10 Oct 2022"


def test_book_risk_counts_a_stock_that_stopped_trading_as_cash():
    px = _prices()
    px.iloc[-20:, 0] = np.nan
    res = book_risk.book_risk(pd.Series({"S0": 50.0, "S1": 50.0}), px, px.mean(axis=1))
    assert res.cash == pytest.approx(0.5)
    assert any("S0" in g and "counted as cash" in g for g in res.gaps)


# ── the live month ───────────────────────────────────────────────────────────
def test_the_fill_day_itself_has_a_return():
    """On 1 Oct and 1 Dec 2026 the live month read "no return yet", though the
    old book had earned the session."""
    px = _prices("2026-09-01")
    bench = px.mean(axis=1)
    meta = _run(px, "fill_day", _benchmark_close=bench)["live_meta"]
    assert meta["fill_date"] == px.index[-1]
    assert meta["strategy_mtd"] is not None
    assert meta["strategy_mtd"] == pytest.approx((1 + meta["mtd_pre_fill"]) * (1 - meta["mtd_cost"]) - 1, abs=1e-9)
    assert meta["benchmark_mtd"] == pytest.approx(bench.iloc[-1] / bench.iloc[-2] - 1, rel=1e-9)


def test_a_month_sold_out_to_cash_keeps_its_cost_and_its_return():
    px = _prices("2026-09-10")
    crash = (px.index >= "2026-08-17") & (px.index <= "2026-08-31")
    px.loc[crash] = px.loc[crash].mul(np.linspace(0.97, 0.5, crash.sum()), axis=0)
    px.loc[px.index > "2026-08-31"] = px.loc["2026-08-31"].to_numpy()
    res = _run(px, "all_cash")
    assert res["live_book"].empty, "nothing passes the trend filter at the end of August"
    meta = res["live_meta"]
    assert meta["mtd_cost"] == pytest.approx(0.5 * 30 / 1e4, rel=1e-6), "half a round trip: the whole book sold"
    assert meta["strategy_mtd"] == pytest.approx(-meta["mtd_cost"], abs=1e-9)


# ── the record's figures ─────────────────────────────────────────────────────
def test_a_first_month_loss_is_a_drawdown():
    """Measured from the end of the first month, a record opening at -10% read 0%."""
    months = {f"2026-0{i}": {"strategy": r, "benchmark": 0.0} for i, r in ((1, -0.10), (2, 0.05))}
    s = summary_stats({"months": months})
    assert min(v for k, v in s.items() if "drawdown" in k and v is not None) == pytest.approx(-0.10)


def test_the_reset_after_a_good_friday_month_end_is_found():
    """30 Mar 2029 is Good Friday, so March's last session is the 29th."""
    idx = pd.bdate_range("2028-10-02", "2029-05-31").drop(pd.Timestamp("2029-03-30"))
    eq = pd.Series(100.0, idx)
    eq.loc["2029-04-02":] = 200.0
    assert fixed_buy_weight(eq, (3, 9), 0.05) == pytest.approx(0.05)


def test_standing_weights_without_a_book_is_none():
    assert standing_weights(None, _prices()) is None


# ── small readers ────────────────────────────────────────────────────────────
def test_a_share_class_can_be_typed_with_a_dot():
    assert parse_holdings("BRK.B 480, brk/b, BF.B@40, NVDA") == [("BRK-B", 480.0), ("BF-B", 40.0), ("NVDA", None)]


def test_a_restated_history_is_not_served_the_old_sweep():
    px = _prices()
    moved = px.copy()
    moved.iloc[10, 0] *= 1.5
    assert sweep._prices_fingerprint(px) != sweep._prices_fingerprint(moved)
    assert sweep._prices_fingerprint(px) == sweep._prices_fingerprint(px.copy())


# ── the forward shadows ──────────────────────────────────────────────────────
def test_a_recorded_shadow_month_stands_until_the_record_changes(capsys):
    kept = {"weight": 0.8, "strategy": 0.05, "benchmark": 0.01, "shadow": 0.042, "recorded_on": "2026-12-02"}
    fresh = {"weight": 0.7, "strategy": 0.05, "benchmark": 0.01, "shadow": 0.038}
    log = []
    assert settle("2026-11", fresh, kept, log, "2027-01-05") == kept and log == []
    assert "recorded value stands" in capsys.readouterr().out
    struck = settle("2026-11", {**fresh, "strategy": 0.06}, kept, log, "2027-01-05")
    assert struck["shadow"] == 0.038 and struck["recorded_on"] == "2026-12-02"
    assert log[0]["previous_shadow"] == 0.042 and log[0]["new_shadow"] == 0.038
    assert settle("2026-12", fresh, None, log, "2027-01-05")["recorded_on"] == "2027-01-05"


# ── the backtest's rules file ────────────────────────────────────────────────
def test_the_rules_file_states_the_live_weighting_and_all_the_cash():
    """It read the caps' cash only, and nothing of the six-monthly reset."""
    from src.engine.backtest_export import RunSpec, rules_table, trades_table

    res = _run(_prices(), "rules", hold_cap=0.4, buy_size=0.05, weight_reset_months=(3, 9))
    eq, w = res["equity_curve"], res["weighting"]
    assert w["cash_max"] > res["stats"]["cap_cash_max"], "buys of 5% leave cash the caps did not"
    text = rules_table(RunSpec(
        mode="Live system", universe="Test", benchmark="S&P 500", first_fill=eq.index[0], last_session=eq.index[-1],
        top_n=4, rebal_freq=21, buffer_n=6, weight_method="Equal Weight", cost_bps=30.0, stock_cap=0.25,
        sector_cap=1.0, weights=(0.1, 0.3, 0.3, 0.2, 0.1), liquidity_floor_cr=0.0, price_basis="synthetic",
        has_industry_map=False, stats={**res["stats"], **w}, ema_period=20, high_pct=0.0,
        generated="2026-12-25"), trades_table(res["closed_trades"])).to_csv()
    assert f"{w['cash_max']:.1%}" in text and "40%" in text and "March" in text


def test_a_held_stock_that_stopped_trading_is_marked_open_at_its_last_price():
    from src.engine.model_record import with_live_month

    px = _prices("2026-09-10")
    held = _run(px, "ended0")["live_book"]["Symbol"].iloc[0]
    px.loc["2026-09-02":, held] = np.nan
    res = _run(px, "ended1", backtest_months=9)
    last = res["live_meta"]["price_ended"].get(held)
    assert last == pd.Timestamp("2026-09-01")
    row = with_live_month(res)["closed_trades"].query("Symbol == @held and Status == 'Open'").iloc[-1]
    assert "no price since 01 Sep 2026" in row["Reason for Exit"] and "01 Sep 2026" in row["Exit Date"]
