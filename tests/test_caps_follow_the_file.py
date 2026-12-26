"""SanDisk's corrected cap stayed hidden behind the nightly ranking table (26 Dec 2026)."""

import pandas as pd

from src.loaders.mcap_loader import with_market_caps


def test_the_published_table_takes_the_files_caps():
    table = pd.DataFrame({"Symbol": ["SNDK", "XYZ"], "Rank": [1, 2], "Market Cap ($B)": [112.0, 5.0]})
    out = with_market_caps(table, pd.Series({"SNDK": 99.557e9}))
    assert out["Market Cap ($B)"].tolist() == [99.557, 5.0]
    assert out["Rank"].tolist() == [1, 2]
    assert table["Market Cap ($B)"].tolist() == [112.0, 5.0]      # the cached table is not written to


def test_no_caps_leaves_the_table_alone():
    table = pd.DataFrame({"Symbol": ["SNDK"], "Market Cap ($B)": [112.0]})
    assert with_market_caps(table, pd.Series(dtype=float)) is table
