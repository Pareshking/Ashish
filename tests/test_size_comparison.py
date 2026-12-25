"""The size comparisons set price index against price index.

The benchmark carries dividends and the size indices do not. Compared with it,
the S&P 500 itself trailed "the S&P 500" by its own dividends.
"""
import numpy as np
import pandas as pd
import pytest

from src.engine.market_questions import leaders_answer, trend_answer
from src.engine.size_leadership import size_leadership

DAYS = pd.bdate_range("2025-01-01", periods=420)


def _path(yearly: float) -> pd.Series:
    return pd.Series(100 * (1 + yearly) ** (np.arange(len(DAYS)) / 252), index=DAYS)


LARGE, WITH_DIVIDENDS, SMALL = _path(0.10), _path(0.12), _path(0.11)


def test_the_sp500_has_one_vote_in_the_trend():
    sizes = {"S&P 500": LARGE, "S&P 400": SMALL}
    names = [m.name for m in trend_answer(WITH_DIVIDENDS, sizes, None).measures]
    alone = [m.name for m in trend_answer(WITH_DIVIDENDS, {"S&P 400": SMALL}, None).measures]
    assert names == alone


def test_the_sp500_neither_leads_nor_trails_itself():
    prices = pd.DataFrame({f"S{i}": _path(0.05 + i / 100) for i in range(6)})
    industry = pd.Series("Software", index=prices.columns)
    got = leaders_answer(prices, industry, WITH_DIVIDENDS, {"S&P 500": LARGE, "S&P 600": SMALL})
    size = {name: six for name, six, _ in got.size}
    assert size["S&P 500"] == pytest.approx(0)
    assert size["S&P 600"] > 0, "ahead on price, though behind the S&P 500 with dividends"


def test_size_table_compares_with_the_price_index():
    levels = pd.concat([pd.DataFrame({"date": DAYS, "index": key, "close": s.values})
                        for key, s in (("sp500", LARGE), ("sp400", SMALL), ("sp600", SMALL))])
    table = size_leadership(levels, WITH_DIVIDENDS).table
    assert table.at["S&P 500", "6M vs 500"] == pytest.approx(0)
    assert table.at["S&P 600", "6M vs 500"] > 0
