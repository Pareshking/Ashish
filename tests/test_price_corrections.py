"""data/price_corrections.csv: events Yahoo left out, applied on read."""

import pandas as pd
import pytest

from src.loaders import price_store as ps


@pytest.fixture
def store(tmp_path, monkeypatch):
    d = str(tmp_path / "prices")
    fix = tmp_path / "corrections.csv"
    fix.write_text("Symbol,ExDate,PrevDate,YahooMove,Factor\nAAA,2026-04-01,2026-03-31,0.8,0.9\n")
    real = ps.read_corrections
    monkeypatch.setattr(ps, "read_corrections", lambda path=str(fix): real(path))

    def write(closes):
        rows = pd.DataFrame({"Date": pd.to_datetime(["2026-03-30", "2026-03-31", "2026-04-01"]), "Symbol": "AAA",
                             "High": closes, "Low": closes, "Close": closes, "Volume": [900, 900, 900]})
        ps.store(pd.concat([rows, rows.assign(Symbol="BBB")]), pd.Timestamp("2026-12-24"), d)
    return d, write


def test_prices_before_the_event_are_scaled_and_value_traded_is_kept(store):
    d, write = store
    write([100.0, 100.0, 80.0])
    w = ps.read_wide(["Close", "Volume"], d)
    assert w["Close"]["AAA"].round(4).tolist() == [90.0, 90.0, 80.0]
    assert w["Volume"]["AAA"].round(4).tolist() == [1000.0, 1000.0, 900.0]
    assert w["Close"]["BBB"].tolist() == [100.0, 100.0, 80.0]
    long = ps.read_long(d)
    assert long.loc[long["Symbol"] == "AAA", "Close"].round(4).tolist() == [90.0, 90.0, 80.0]
    raw = ps.read_long(d, corrected=False)
    assert raw.loc[raw["Symbol"] == "AAA", "Close"].tolist() == [100.0, 100.0, 80.0]


def test_a_later_split_leaves_the_correction_in_force(store):
    d, write = store
    write([50.0, 50.0, 40.0])
    assert ps.read_wide(["Close"], d)["Close"]["AAA"].round(4).tolist() == [45.0, 45.0, 40.0]


def test_once_yahoo_repairs_its_history_nothing_is_applied(store):
    d, write = store
    write([90.0, 90.0, 80.0])
    assert ps.read_wide(["Close"], d)["Close"]["AAA"].tolist() == [90.0, 90.0, 80.0]


def test_the_committed_file_is_well_formed():
    c = pd.read_csv(ps.CORRECTIONS_FILE)
    assert (c["Factor"].between(0.01, 100)).all() and c["Evidence"].str.len().min() > 40


def test_several_corrections_on_one_symbol_compose(store, tmp_path):
    d, write = store
    (tmp_path / "corrections.csv").write_text(
        "Symbol,ExDate,PrevDate,YahooMove,Factor\n"
        "AAA,2026-03-31,2026-03-30,0.95,0.9\nAAA,2026-04-01,2026-03-31,0.8,0.5\n")
    write([100.0, 95.0, 76.0])
    long, w = ps.read_long(d), ps.read_wide(["Close", "Volume"], d)
    assert w["Close"]["AAA"].round(3).tolist() == [45.0, 47.5, 76.0]
    assert long.loc[long["Symbol"] == "AAA", "Close"].round(3).tolist() == [45.0, 47.5, 76.0]
    assert w["Volume"]["AAA"].round(3).tolist() == [2000.0, 1800.0, 900.0]


def _actions(tmp_path, monkeypatch, rows, fixes=""):
    f, g = tmp_path / "actions.csv", tmp_path / "action_corrections.csv"
    f.write_text("Date,Symbol,Dividend,Split\n" + rows)
    g.write_text("Symbol,Date,YahooDividend,YahooSplit,Dividend,Split\n" + fixes)
    real = ps.read_action_corrections
    monkeypatch.setattr(ps, "read_action_corrections", lambda path=str(g): real(path))
    return str(f)


def test_dividends_before_a_corrected_event_scale_with_the_prices(store, tmp_path, monkeypatch):
    d, write = store
    write([100.0, 100.0, 80.0])
    f = _actions(tmp_path, monkeypatch, "2026-03-31,AAA,1.0,0\n2026-04-01,AAA,1.0,0\n2026-03-31,BBB,1.0,0\n")
    a = ps.read_actions(f, prices_dir=d).set_index(["Symbol", "Date"])["Dividend"]
    assert a.round(6).tolist() == [0.9, 1.0, 1.0]
    assert ps.read_actions(f, corrected=False)["Dividend"].tolist() == [1.0, 1.0, 1.0]


def test_a_wrong_dividend_record_is_replaced_only_while_yahoo_still_has_it(store, tmp_path, monkeypatch):
    d, _ = store
    fixes = "BBB,2026-04-01,15,0.5,0,0.5\nCCC,2026-04-01,0,0,1.6,0\n"
    f = _actions(tmp_path, monkeypatch, "2026-04-01,BBB,15,0.5\n", fixes)
    a = ps.read_actions(f, prices_dir=d)
    assert a[["Symbol", "Dividend", "Split"]].values.tolist() == [["BBB", 0.0, 0.5], ["CCC", 1.6, 0.0]]
    f = _actions(tmp_path, monkeypatch, "2026-04-01,BBB,0.2,0.5\n2026-04-01,CCC,1.6,0\n", fixes)
    a = ps.read_actions(f, prices_dir=d)
    assert a[["Symbol", "Dividend", "Split"]].values.tolist() == [["BBB", 0.2, 0.5], ["CCC", 1.6, 0.0]]


def test_a_split_yahoo_records_without_adjusting_is_named():
    """International Paper, 7 Dec 2026: the 1.118 recorded, 32.73 left as it was."""
    from scripts.sync_prices import unapplied_splits

    def rows(sym, closes, days=("2026-12-04", "2026-12-07")):
        return pd.DataFrame({"Date": pd.to_datetime(list(days)[:len(closes)]), "Symbol": sym, "Close": closes})

    stored = pd.concat([rows("IP", [32.73]), rows("OK", [100.0])])
    fresh = pd.concat([rows("IP", [32.73, 32.05]), rows("OK", [50.0, 51.0])])
    acts = pd.DataFrame({"Date": pd.to_datetime(["2026-12-07"] * 2), "Symbol": ["IP", "OK"], "Dividend": 0.0, "Split": [1.118, 2.0]})
    assert unapplied_splits(stored, fresh, acts) == ["IP 1.118 on 2026-12-07"]


def test_every_committed_correction_is_in_force():
    """A row whose guard no longer matches does nothing: find out here."""
    c = ps.read_corrections()
    assert len(ps.active_corrections()) == len(c)
    raw = ps.read_actions(corrected=False).groupby(["Symbol", "Date"])[["Dividend", "Split"]].sum()
    for r in ps.read_action_corrections().itertuples():
        d, s = raw.loc[(r.Symbol, r.Date)] if (r.Symbol, r.Date) in raw.index else (0, 0)
        assert (d, s) == pytest.approx((r.YahooDividend, r.YahooSplit), abs=1e-4), r.Symbol
        assert len(r.Evidence) > 40


def test_paramount_reads_its_own_prices():
    """Yahoo's PARA is another company, about 100,000 a share in 2022."""
    from src.engine import index_universe as iu
    from src.engine import membership as mem

    members = mem.members_on(iu.index_history("sp500"), pd.Timestamp("2023-06-30"), canonical=True)
    assert "SKYD" in members and "PARA" not in members


def test_istar_and_the_safehold_it_absorbed_are_two_companies():
    """Yahoo's SAFE before 31 Mar 2023 is iStar's history (listed as STAR), not Safehold's."""
    from src.engine import index_universe as iu
    from src.engine import membership as mem

    for timeline in (iu.index_history("sp600"), mem.load_history()):
        raw = mem.members_on(timeline, pd.Timestamp("2022-06-30"))
        assert {"STAR", "SAFE-202303"} <= raw and "SAFE" not in raw
        read = mem.members_on(timeline, pd.Timestamp("2022-06-30"), canonical=True)
        assert {"SAFE", "SAFE-202303"} <= read and "STAR" not in read
        after = mem.members_on(timeline, pd.Timestamp("2023-06-30"), canonical=True)
        assert "SAFE" in after and "SAFE-202303" not in after


def test_one_bad_close_is_replaced_on_that_day_only(store, monkeypatch, tmp_path):
    d, write = store
    f = tmp_path / "closes.csv"
    f.write_text("Symbol,Date,PrevDate,StoredMove,PrevClose,Close,High,Low\nAAA,2026-03-31,2026-03-30,1.2,50,51,52,49\n")
    real = ps.read_close_corrections
    monkeypatch.setattr(ps, "read_close_corrections", lambda path=str(f): real(path))
    write([100.0, 120.0, 96.0])          # the event correction of 1 Apr (0.8) applies as well
    want = {"Close": [90.0, 91.8, 96.0], "High": [90.0, 93.6, 96.0], "Low": [90.0, 88.2, 96.0]}
    w, long = ps.read_wide(list(want), d), ps.read_long(d)
    for c, v in want.items():
        assert w[c]["AAA"].round(3).tolist() == v
        assert long.loc[long["Symbol"] == "AAA", c].astype(float).round(3).tolist() == v
    assert w["Close"]["BBB"].tolist() == [100.0, 120.0, 96.0]
    write([50.0, 60.0, 48.0])            # a later split: still wrong, still mended
    assert ps.read_wide(["Close"], d)["Close"]["AAA"].round(3).tolist() == [45.0, 45.9, 48.0]
    write([100.0, 102.0, 81.6])          # Yahoo has mended it: left alone
    assert ps.read_wide(["Close"], d)["Close"]["AAA"].iloc[1] == pytest.approx(102 * 0.9, abs=1e-3)


def test_every_committed_close_correction_is_in_force_and_inside_its_day():
    c = ps.read_close_corrections()
    assert len(c) and len(ps.close_fixes()) == len(c) and c["Evidence"].str.len().min() > 40
    assert (c["Low"] <= c["Close"]).all() and (c["Close"] <= c["High"]).all()
    assert not c.duplicated(["Symbol", "Date"]).any()
