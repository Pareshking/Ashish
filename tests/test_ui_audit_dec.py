"""Faults found by driving every page (website audit, 25 Dec 2026)."""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.ui import formats, lw_chart, screener_table, theme
from src.ui.views import stock_view


def _node(script: str) -> str:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    return subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout


def test_panes_of_different_lengths_share_one_time_axis():
    """Breadth drew the index over the 200D EMA share ten months out of step:
    the panes are synchronised by bar number, and the share starts later."""
    js = lw_chart._JS
    start, end = js.index("const DAYS="), js.index("const charts=[]")
    spec = [{"series": [{"data": [{"time": f"2026-01-0{d}", "value": d} for d in range(1, 6)]}]},
            {"series": [{"data": [{"time": f"2026-01-0{d}", "value": d} for d in range(4, 6)]}]}]
    out = json.loads(_node(f"const SPEC={json.dumps(spec)};{js[start:end]}"
                           "console.log(JSON.stringify(SPEC.map(p=>padded(p.series[0].data))))"))
    assert [r["time"] for r in out[0]] == [r["time"] for r in out[1]]
    assert [r.get("value") for r in out[1]] == [None, None, None, 4, 5]
    assert "ser.setData(padded(" in js


def test_shared_tables_sort_losses_and_dates_by_value():
    """"−9.0%" (U+2212) sorted as text and "2 Nov 2026" by its day number."""
    cells = ["+4.1%", "−9.0%", "0.9%", "−13.30%", "$1,234.50", "▼ 3", "▲ 12", "MSI"]
    got = json.loads(_node(theme._SORT_VALUE_JS + f"console.log(JSON.stringify({json.dumps(cells)}.map(sortValue)))"))
    assert got == [4.1, -9.0, 0.9, -13.3, 1234.5, -3, 12, None]
    days = ["30 Oct 2026", "2 Nov 2026", "1 Jan 2027"]
    vals = json.loads(_node(theme._SORT_VALUE_JS + f"console.log(JSON.stringify({json.dumps(days)}.map(sortValue)))"))
    assert vals == sorted(vals)


def _row(**kw):
    return {"Symbol": "AAA", "Rank": 1, "CMP": 10.0, "Industry": "Energy", "Indices": "SP400", **kw}


def test_a_row_opens_the_screeners_own_address():
    """"?stock=" reopened the page the row was on first, and Back was trapped there."""
    assert "'screener?stock='" in screener_table._JS
    assert "location.search" not in screener_table._JS


def test_the_index_column_names_the_index_and_qualified_opens_best_first():
    html = screener_table.table_html(pd.DataFrame([_row()]), None, "Core")
    assert '<span class="tag">S&amp;P 400</span>' in html and "SP400" not in html
    assert 'data-first="asc"' in html.split("Qualified #")[0].rsplit("<th", 1)[1]


def test_large_volumes_read_in_thousands_for_a_screen_reader():
    assert lw_chart._value(2827942, "int") == "2,827,942"


def test_a_shortened_amount_never_reads_a_thousand_of_its_unit():
    assert formats.usd_short(999_960_000) == "$1.0B"
    assert formats.usd_short(999_400_000) == "$999.4M"


def test_a_return_that_rounds_to_zero_has_no_sign():
    assert stock_view._signed_pct(-0.0002) == "0.0%"


def test_the_52_week_low_is_a_close_like_the_high():
    idx = pd.bdate_range("2026-01-01", periods=5)
    close = pd.DataFrame({"A": [10.0, 9.0, 11, 12, 10]}, index=idx)
    low = close - 2
    assert stock_view._year_low("A", close, low) == 9.0
    assert stock_view._year_low("A", None, low) == 7.0


def test_the_stock_chart_draws_traded_prices_not_dividend_adjusted_ones(monkeypatch):
    """Dividend-adjusted closes under traded highs and lows put an old bar's
    close below its own low."""
    from src.ui import charts, stock_chart

    idx = pd.bdate_range("2026-01-01", periods=80)
    close = pd.DataFrame({"A": np.linspace(100, 110, 80)}, index=idx)
    adj = close * np.linspace(0.95, 1.0, 80)[:, None]
    seen = {}
    monkeypatch.setattr(stock_chart, "render_stock_panes", lambda sym, c, **kw: seen.update(close=c, **kw))
    rank = pd.DataFrame([_row(Symbol="A")])
    charts.render_stock_chart("A", rank, adj, high_prices=close + 1, low_prices=close - 1, close_prices=close)
    assert (seen["close"] >= seen["low"].reindex(seen["close"].index)).all()
    assert seen["overlays"]["50 EMA"].iloc[-1] == pytest.approx(
        close["A"].ewm(span=50, min_periods=10).mean().iloc[-1])


@pytest.mark.parametrize("page", ["watchlist", "breadth"])
def test_an_empty_state_still_ends_with_the_footer(page):
    from streamlit.testing.v1 import AppTest

    def app(page):
        import numpy as np
        import pandas as pd
        import streamlit as st

        idx = pd.bdate_range("2025-01-01", periods=300)
        px = pd.DataFrame({"A": np.linspace(100, 120, 300), "B": np.linspace(50, 60, 300)}, index=idx)
        rank = pd.DataFrame({"Symbol": ["A", "B"], "Rank": [1, 2], "Industry": ["Energy", "Energy"]})
        if page == "watchlist":
            from src.ui.views.watchlist_view import render_watchlist_view
            render_watchlist_view(rank, px)
        else:
            from src.ui.views.breadth_view import render_breadth_view
            st.session_state["br_sel_mas"] = []
            render_breadth_view(rank, px)

    at = AppTest.from_function(app, args=(page,), default_timeout=60).run()
    assert not at.exception
    assert any("©" in e.proto.body for e in at.get("html"))


def test_no_text_on_the_site_still_describes_indian_trading_costs():
    import inspect

    from src.ui.views import backtest_view

    src = inspect.getsource(backtest_view)
    assert "STT" not in src and "GST" not in src and "Stamp duty" not in src


def test_reset_writes_every_filter_back_to_its_default(monkeypatch):
    """Popping the keys left the browser's own copies, which came back with the
    next click."""
    from types import SimpleNamespace

    from src.ui.views import ranking_view as rv
    fake = SimpleNamespace(session_state={"rank_only_passing": True, "rank_quick_pills": "x"},
                           query_params={"pass": "1", "view": "movers"})
    monkeypatch.setattr(rv, "st", fake)
    rv._reset_screener_filters()
    assert set(rv._FILTER_DEFAULTS) == set(rv._URL_KEYS)
    for key, value in rv._FILTER_DEFAULTS.items():
        assert fake.session_state[key] == value
    assert fake.query_params == {}


def test_phone_return_and_drawdown_figures_are_not_clipped():
    """The phone places them 76px outside their boxes; `overflow: hidden` from
    the desktop rule made all of them invisible."""
    from pathlib import Path
    css = Path("src/ui/theme.py").read_text(encoding="utf-8")
    phone = css[css.index(".gp-ret { grid-area: ret"):]
    assert ".gp-ret, .gp-dd { overflow: visible; }" in phone
