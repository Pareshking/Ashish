"""Stage 12's inputs (scripts/research_long_history.py) on made-up members."""

import pandas as pd

from scripts import research_long_history as H
from src.engine.membership import members_on


def test_timeline_keeps_half_open_spans():
    days = pd.bdate_range("2000-01-03", periods=60)
    iv = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "OLD"],
                       "start": pd.to_datetime(["1990-01-01", "1990-01-01", "2000-02-01", "1990-01-01"]),
                       "end": pd.to_datetime([None, "2000-02-01", None, "1999-12-01"])})
    t = H.timeline(iv, days)
    assert t["baseline"] == {"date": "2000-01-03", "symbols": ["AAA", "BBB"]}
    assert set(members_on(t, "2000-01-31")) == {"AAA", "BBB"}
    assert set(members_on(t, "2000-02-01")) == {"AAA", "CCC"}


def test_a_dated_ticker_never_takes_todays_owner_sector():
    s = H.sectors(["AAPL", "AAPL-200001", "ZZZZQ"])
    assert not s["AAPL"].startswith("Unknown")
    assert s["AAPL-200001"] == "Unknown AAPL-200001"
    assert s["ZZZZQ"] == "Unknown ZZZZQ"
