"""The size comparisons carry dividends: the funds SPY, IJH and IJR."""
import pandas as pd

from src.loaders import index_levels


def test_total_levels_are_the_funds_with_dividends():
    b = index_levels.benchmarks()
    wide = index_levels.fetch_total_levels().pivot(index="date", columns="index", values="close")
    assert set(wide.columns) == set(index_levels.SIZE_KEYS)
    for col, key in index_levels.TOTAL_KEYS.items():
        pd.testing.assert_series_equal(wide[key].dropna(), b[col].dropna(), check_names=False, check_freq=False)
    assert wide.dropna().index[-1] == b["bench_tr"].dropna().index[-1]
