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
