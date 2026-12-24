import pandas as pd

from scripts import sync_prices as sp
from src.loaders import price_store as ps


def _r(sym, dates, closes):
    return ps.normalise(pd.DataFrame({"Date": pd.to_datetime(dates), "Symbol": sym,
                                      "High": closes, "Low": closes, "Close": closes, "Volume": 1}))


def test_restated_detects_split_rebasing():
    stored = pd.concat([_r("A", ["2026-11-05", "2026-11-06"], [100, 102]), _r("B", ["2026-11-05", "2026-11-06"], [10, 11])])
    fresh = pd.concat([_r("A", ["2026-11-05", "2026-11-06"], [50, 51]), _r("B", ["2026-11-05", "2026-11-06"], [10, 11.001])])
    assert sp.restated(stored, fresh) == ["A"]


def test_settled_only_drops_holiday_and_future():
    rows = _r("A", ["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"], [1, 2, 3, 4])
    out = sp.settled_only(rows, pd.Timestamp("2026-11-27").date())
    assert [d.day for d in out["Date"]] == [25, 27]          # 26 Thanksgiving, 30 not settled


def test_thin_new_session_is_held_back():
    rows = pd.concat([_r(s, ["2026-11-09"], [1]) for s in "ABCDEFGHIJ"] + [_r("A", ["2026-11-10"], [1])])
    kept, notes = sp.coverage_ok(rows, 10)
    assert set(kept["Date"].dt.day) == {9} and "held back" in notes[0]


def _stored(n=20):
    return pd.concat([_r(f"S{i:02d}", ["2026-12-21", "2026-12-22"], [10.0, 11.0]) for i in range(n)], ignore_index=True)


def _nasdaq(prev=11.0, sessions=("2026-12-22", "2026-12-23")):
    def history(sym, start, end):
        rows = _r(sym, list(sessions), [prev, 12.0][: len(sessions)])
        return rows
    return history


def test_a_late_yahoo_session_is_filled_from_nasdaq(monkeypatch):
    monkeypatch.setattr(sp.nasdaq, "history", _nasdaq())
    stored, target = _stored(), pd.Timestamp("2026-12-23").date()
    out = sp.fill_from_nasdaq(_r("S00", ["2026-12-23"], [12.5]), stored, sorted(stored["Symbol"].unique()), target, target)
    assert out["Symbol"].nunique() == 20 and set(out["Date"].dt.day) == {23}
    assert out.loc[out["Symbol"] == "S00", "Close"].tolist() == [12.5]      # Yahoo's own row is kept
    assert sp.coverage_ok(out, 20)[1] == []


def test_a_rebased_symbol_is_not_filled(monkeypatch):
    # Split on the target session: Nasdaq's earlier close no longer equals ours.
    monkeypatch.setattr(sp.nasdaq, "history", _nasdaq(prev=5.5))
    stored, target = _stored(), pd.Timestamp("2026-12-23").date()
    empty = ps.normalise(None)
    assert sp.fill_from_nasdaq(empty, stored, sorted(stored["Symbol"].unique()), target, target).empty


def test_nasdaq_down_or_late_is_asked_only_a_few_times(monkeypatch):
    calls = []

    def down(sym, start, end):
        calls.append(sym)
        raise sp.nasdaq.NasdaqUnavailable("x")
    monkeypatch.setattr(sp.nasdaq, "history", down)
    stored, target = _stored(), pd.Timestamp("2026-12-23").date()
    assert sp.fill_from_nasdaq(ps.normalise(None), stored, sorted(stored["Symbol"].unique()), target, target).empty
    assert len(calls) == sp.NASDAQ_PROBE


def test_gap_start_finds_interior_holes_only():
    days = ["2026-12-18", "2026-12-21", "2026-12-22"]
    stored = pd.concat([_r("FULL", days, [1, 1, 1]), _r("HOLE", [days[0], days[2]], [1, 1]),
                        _r("NEW", days[1:], [1, 1]), _r("GONE", days[:2], [1, 1])], ignore_index=True)
    assert sp.gap_start(stored, "2026-12-22") == {"HOLE": pd.Timestamp("2026-12-21")}
