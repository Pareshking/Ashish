"""Month-end, window and history rules of the market questions."""
import numpy as np
import pandas as pd
import pytest

from src.core import market_time as mt
from src.engine import market_questions as mq
from src.engine import momentum_health as mh
from src.engine.size_leadership import INDICES, size_leadership

DAYS = pd.DatetimeIndex([d for d in pd.bdate_range("2024-06-03", "2026-12-24") if mt.is_session(d.date())])


def _walk(seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(DAYS)))), index=DAYS)


def test_a_month_counts_on_its_last_session_not_its_last_calendar_day():
    s = _walk(1)
    friday, monday = pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-02")
    ends = s.loc[:friday].groupby(s.loc[:friday].index.to_period("M")).last()
    want = (ends.iloc[-1] / ends.iloc[-10:].mean() - 1) * 100
    assert mq.ten_month_gap(s, friday) == pytest.approx(want)
    assert mq.ten_month_gap(s, monday) == pytest.approx(want)
    # The day before, October is still running.
    assert mq.ten_month_gap(s, pd.Timestamp("2026-10-29")) != pytest.approx(want)


def test_the_ten_month_history_ends_at_the_reading_shown():
    s = _walk(2)          # ends 24 Dec 2026: December is not over
    history = mq._ten_month_series(s)
    assert history.index[-1] == pd.Timestamp("2026-11-30")
    assert history.iloc[-1] == pytest.approx(mq.ten_month_gap(s, s.index[-1]))


def test_size_figures_are_the_same_wherever_they_are_shown():
    # A month before 21 Dec 2026 is a Saturday: one block opened on the Friday,
    # the other on the Monday.
    end = pd.Timestamp("2026-12-21")
    closes = {key: _walk(i + 3).loc[:end] for i, (key, _) in enumerate(INDICES)}
    levels = pd.concat([pd.DataFrame({"date": s.index, "index": k, "close": s.values}) for k, s in closes.items()])
    table = size_leadership(levels, _walk(9).loc[:end]).table
    for key, name in INDICES:
        for months in (1, 6):
            assert mq._rel(closes[key], closes["sp500"], end, months) == pytest.approx(
                table.at[name, f"{months}M vs 500"] * 100)


def test_an_index_too_short_for_the_window_has_no_figure():
    s = _walk(4)
    assert mq._rel(s.iloc[-60:], s, s.index[-1], 6) is None


def test_one_measure_has_one_percentile():
    prices = pd.DataFrame({f"S{i}": _walk(20 + i) for i in range(12)})
    bench = _walk(5)
    name = "Stocks above their 200D EMA"
    breadth = {m.name: m for m in mq.breadth_answer(prices, bench).measures}[name]
    trend = {m.name: m for m in mq.trend_answer(bench, {}, mq._share_above_ema(prices, 200)).measures}[name]
    assert trend.history == breadth.history


def test_momentum_health_waits_for_the_months_last_session():
    assert not mh._complete(pd.Timestamp("2026-12-28"))
    assert not mh._complete(pd.Timestamp("2026-11-27"))
    assert mh._complete(pd.Timestamp("2026-10-30"))


def test_momentum_health_scores_the_index_as_it_stood(monkeypatch):
    from scripts.build_momentum_health import spreads_as_the_index_stood

    monkeypatch.setattr(mh, "MIN_STOCKS", 10)
    today = [f"A{i}" for i in range(20)]
    prices = pd.DataFrame({s: _walk(40 + i) for i, s in enumerate([*today, "LEFT", "NEVER"])})
    history = {"baseline": {"date": "2025-12-31", "symbols": [*today[1:], "LEFT"]},
               "changes": [{"date": "2026-06-30", "added": ["A0"], "removed": ["LEFT"]}]}
    got = spreads_as_the_index_stood(prices, history, today)
    assert not got["month"].duplicated().any()
    assert list(got["month"][-13:]) == [str(p) for p in pd.period_range("2025-11", "2026-11", freq="M")]
    assert (got["n"] == 20).all(), "never the former member beside today's list, nor a stock never listed"
    first = mh.monthly_spreads(prices[[*today[1:], "LEFT"]], None, first_month=pd.Period("2025-12", "M"))
    assert got.set_index("month")["spread"]["2026-01"] == pytest.approx(first.set_index("month")["spread"]["2026-01"])


def test_unreadable_records_are_reported(tmp_path, monkeypatch):
    from src.engine import corporate_actions, membership

    said = []
    for module in (corporate_actions, membership):
        monkeypatch.setattr(module.logger, "error", lambda *a: said.append(a[0]))
    bad = tmp_path / "broken.json"
    bad.write_text("{")
    assert membership.load_history_or_none(bad) is None
    assert corporate_actions.load_events(bad) == []
    assert len(said) == 2
