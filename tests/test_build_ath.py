import pandas as pd

from scripts import build_ath


def test_the_high_is_the_highest_close_and_an_empty_symbol_does_not_stop_the_nightly(monkeypatch):
    # Closes, not intraday highs (owner, 25 Dec 2026). idxmax over an all-NaN
    # group raised and stopped every nightly run from 11 Nov 2026.
    long = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-10", "2026-11-11", "2010-01-04", "2010-01-05", "2010-01-05"]),
        "Symbol": ["AAA", "AAA", "OLD", "OLD", "NONE"],
        "High": [13.0, 12.0, float("nan"), float("nan"), 5.0],
        "Low": [9.0, 11.0, float("nan"), float("nan"), 4.0],
        "Close": [9.5, 11.5, 20.0, 21.0, float("nan")],
        "Volume": [1, 1, 1, 1, 1],
    })
    monkeypatch.setattr(build_ath.ps, "read_long", lambda: long)
    out = build_ath.from_store()
    assert out["Symbol"].tolist() == ["AAA", "OLD"]
    assert out["ATH"].tolist() == [11.5, 21.0]
    assert out["ATHDate"].dt.day.tolist() == [11, 5]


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


def test_a_split_yahoo_did_not_apply_leaves_the_high_alone():
    base = pd.DataFrame({"Symbol": ["IP"], "ATH": [60.0], "ATHDate": ["1999-03-01"], "AsOf": "2026-12-04"})
    first = pd.Series(pd.to_datetime(["2008-01-02"]), index=["IP"])
    day = pd.Timestamp("2026-12-07")
    acts = pd.DataFrame({"Date": [day], "Symbol": ["IP"], "Dividend": 0.0, "Split": [1.118]})
    assert build_ath.carried(base, first, acts, frozenset({("IP", day)}))["ATH"].tolist() == [60.0]


def test_highs_from_before_the_store_are_asked_for_once_and_corrected_once(monkeypatch, tmp_path):
    # RIG came back to the list with only the store's own high (163.00 against
    # 187.98 in 2007); FHN's of 2004 ignored eight later stock dividends.
    days = pd.to_datetime(["2008-01-02", "2026-12-24"])
    long = pd.concat([pd.DataFrame({"Date": days, "Symbol": s, "High": 50.0, "Close": [10.0, 12.0]}) for s in ("RIG", "FHN")])
    f, uni = tmp_path / "ath.csv", tmp_path / "data"
    uni.mkdir()
    (uni / "universe.csv").write_text("Yahoo\nRIG\nFHN\n")
    f.write_text("Symbol,ATH,ATHDate,AsOf\nFHN,40.0,2004-03-05,2026-12-23\nRIG,12.0,2026-12-24,2026-12-23\n")
    monkeypatch.setattr(build_ath, "ROOT", str(tmp_path))
    monkeypatch.setattr(build_ath.ath_loader, "FILE", str(f))
    monkeypatch.setattr(build_ath.ps, "read_long", lambda: long)
    monkeypatch.setattr(build_ath.ps, "read_actions", lambda: pd.DataFrame(columns=["Date", "Symbol", "Dividend", "Split"]))
    events = pd.DataFrame({"Symbol": ["FHN"], "ExDate": pd.to_datetime(["2008-12-10"]), "Factor": [0.9]})
    monkeypatch.setattr(build_ath.ps, "active_corrections", lambda: events)
    monkeypatch.setattr(build_ath, "unapplied_splits", frozenset)
    asked = []

    def download(tickers, start):
        asked.append(list(tickers))
        i = pd.to_datetime(["2004-03-05", "2007-11-26", "2026-12-24"])
        return pd.concat({"High": pd.DataFrame(5000.0, index=i, columns=tickers), "Close": pd.DataFrame({"RIG": [90.0, 188.0, 999.0], "FHN": [40.0, 30.0, 12.0]}, index=i)[tickers]}, axis=1)
    from scripts import sync_prices
    monkeypatch.setattr(sync_prices, "_download", download)
    for _ in range(2):
        assert build_ath.main([]) == 0
        d = pd.read_csv(f).set_index("Symbol")
        assert d["ATH"].to_dict() == {"FHN": 36.0, "RIG": 188.0}      # 999, inside the store's days, is the store's to say
    assert asked == [["FHN", "RIG"]]


def test_yahoo_down_leaves_the_highs_as_they_were(monkeypatch, tmp_path):
    test_highs_from_before_the_store_are_asked_for_once_and_corrected_once(monkeypatch, tmp_path)
    from scripts import sync_prices

    def down(*a):
        raise RuntimeError("no answer")
    monkeypatch.setattr(sync_prices, "_download", down)
    assert build_ath.main(["--full"]) == 0
    assert pd.read_csv(tmp_path / "ath.csv").set_index("Symbol")["ATH"].to_dict() == {"FHN": 36.0, "RIG": 188.0}
