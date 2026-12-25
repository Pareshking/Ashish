import pandas as pd

from src.engine.breadth import get_recent_hl_events


def test_the_table_shows_the_traded_close():
    # 25 Dec 2026: it showed the dividend-adjusted price, up to 1.9% under the close.
    idx = pd.bdate_range("2026-01-02", periods=60)
    close = pd.DataFrame({"A": [100.0 + i for i in range(60)]}, index=idx)
    adj = close * 0.98
    rank = pd.DataFrame({"Symbol": ["A"], "Industry": ["X"], "Rank": [1]})
    got = get_recent_hl_events(adj, rank, window=30, lookback=2, closes=close)
    assert got["CMP"].tolist() == [159.0, 158.0]
    assert get_recent_hl_events(adj, rank, window=30, lookback=2)["CMP"].tolist() == [159 * 0.98, 158 * 0.98]
