import pandas as pd

from scripts import build_ath


def test_a_symbol_with_no_highs_does_not_stop_the_nightly(monkeypatch):
    # CRSP-derived former-member rows carry closes only (High NaN); idxmax over
    # an all-NaN group raised and stopped every nightly run from 11 Nov 2026.
    long = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-10", "2026-11-11", "2010-01-04", "2010-01-05"]),
        "Symbol": ["AAA", "AAA", "OLD", "OLD"],
        "High": [10.0, 12.0, float("nan"), float("nan")],
        "Low": [9.0, 11.0, float("nan"), float("nan")],
        "Close": [9.5, 11.5, 20.0, 21.0],
        "Volume": [1, 1, 1, 1],
    })
    monkeypatch.setattr(build_ath.ps, "read_long", lambda: long)
    out = build_ath.from_store()
    assert out["Symbol"].tolist() == ["AAA"]
    assert out["ATH"].tolist() == [12.0]


def test_a_high_from_before_a_split_does_not_survive_it():
    # SNDK stayed at 2354.39 after its 8-for-1 split of 20 Nov 2026.
    base = pd.DataFrame({"Symbol": ["SNDK", "OLDHI"], "ATH": [2354.39, 100.0],
                         "ATHDate": ["2026-06-22", "2000-03-01"], "AsOf": "2026-11-19"})
    first = pd.Series(pd.to_datetime(["2025-02-24", "2008-01-02"]), index=["SNDK", "OLDHI"])
    acts = pd.DataFrame({"Date": pd.to_datetime(["2026-11-20", "2026-11-20", "2026-11-01"]),
                         "Symbol": ["SNDK", "OLDHI", "OLDHI"], "Dividend": 0.0, "Split": [8.0, 2.0, 5.0]})
    out = build_ath.carried(base, first, acts)
    assert out["Symbol"].tolist() == ["OLDHI"]      # SNDK's comes from the store, which Yahoo restated
    assert out["ATH"].tolist() == [50.0]            # the split after the file, not the one before it
