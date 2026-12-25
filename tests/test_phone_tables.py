"""Wide tables must scroll inside their own box on a phone (owner, 25 Dec 2026).
Measured in a phone-sized browser; these keep the rules that made it work."""
import re

import pandas as pd

from src.ui import components
from src.ui.views import market_questions_view as mqv


def _html(monkeypatch, fn, *args):
    out = []
    monkeypatch.setattr(components.st, "html", out.append)
    fn(*args)
    return "".join(out)


def test_the_returns_grid_cannot_grow_to_its_table(monkeypatch):
    grid = pd.DataFrame([{"YEAR": 2026, "SERIES": "Strategy", "JAN": 0.01, "CY RETURN": 0.01}])
    page = _html(monkeypatch, components._render_calendar_returns, grid)
    wrap = re.search(r"\.cr-wrap \{ display:grid;[^}]*\}", page).group(0)
    assert "minmax(0,1fr)" in wrap
    assert '<div class="cr-scroll"><table' in page


def test_every_wide_index_table_has_a_scroller():
    import inspect

    src = inspect.getsource(mqv)
    assert re.search(r'qp-scroll\\?"><table><thead><tr><th scope=\\?"col\\?" rowspan', src)
