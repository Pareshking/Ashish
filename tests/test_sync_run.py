"""The nightly price sync end to end, on a small store, with Yahoo faked."""

from datetime import datetime
from functools import partial
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from scripts import sync_prices as sp
from src.core import market_time as mt
from src.loaders import price_store as ps

NY = ZoneInfo("America/New_York")
SYMS = [f"S{i:03d}" for i in range(100)]
NO_ACTIONS = pd.DataFrame(columns=ps.ACTION_COLS)


def sessions(a, b):
    return [pd.Timestamp(d) for d in pd.bdate_range(a, b) if mt.is_session(d.date())]


def bars(syms, days, base=100.0):
    return pd.concat([pd.DataFrame({
        "Date": days, "Symbol": s, "High": [base + i + 1 for i in range(len(days))],
        "Low": [base + i - 1 for i in range(len(days))], "Close": [base + i for i in range(len(days))],
        "Volume": [1_000_000 + 1000 * i for i in range(len(days))]}) for s in syms], ignore_index=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    d = str(tmp_path / "prices")
    af = str(tmp_path / "prices" / "actions.csv")
    fake = SimpleNamespace(**{k: getattr(ps, k) for k in dir(ps) if not k.startswith("__")})
    for name in ("read_long", "read_columns", "store", "replace_symbol", "roll_up"):
        setattr(fake, name, partial(getattr(ps, name), prices_dir=d))
    fake.read_actions = partial(ps.read_actions, af, prices_dir=d)
    fake.write_actions = partial(ps.write_actions, path=af)
    monkeypatch.setattr(sp, "ps", fake)
    monkeypatch.setattr(sp, "universe", lambda: list(w.syms))
    monkeypatch.setattr(sp, "sync_benchmarks", lambda target: None)
    monkeypatch.setattr(sp, "benchmarks_current", lambda target: True, raising=False)
    monkeypatch.setattr(sp, "MEMBERSHIP_FILE", str(tmp_path / "membership.csv"), raising=False)
    monkeypatch.setattr(sp, "UNAPPLIED_FILE", str(tmp_path / "unapplied.csv"), raising=False)

    def silent(sym, start, end):
        raise sp.nasdaq.NasdaqUnavailable("x")
    monkeypatch.setattr(sp.nasdaq, "history", silent)

    def fetch(tickers, start):
        w.asked.append(list(tickers))
        y = w.yahoo[w.yahoo["Symbol"].isin(tickers) & (w.yahoo["Date"] >= pd.Timestamp(start))]
        a = w.actions[w.actions["Symbol"].isin(tickers) & (w.actions["Date"] >= pd.Timestamp(start))]
        return ps.normalise(y), a
    monkeypatch.setattr(sp, "fetch", fetch)

    def seed(rows, today):
        ps.store(rows, today, d)

    def run(day, hour=20):
        w.asked.clear()
        assert sp.run(now=datetime.combine(pd.Timestamp(day).date(), datetime.min.time(), NY).replace(hour=hour)) == 0

    def close(sym):
        r = ps.read_long(d)
        r = r[r["Symbol"] == sym]
        return dict(zip(r["Date"].dt.strftime("%Y-%m-%d"), r["Close"].astype(float)))
    w = SimpleNamespace(dir=d, actions_file=af, syms=list(SYMS), yahoo=None, actions=NO_ACTIONS, asked=[],
                        seed=seed, run=run, close=close, tmp=tmp_path)
    return w


def test_a_refetched_history_shorter_than_ours_is_not_used(world):
    # 25 Dec 2026: asked for its whole history, Yahoo returned one row for each
    # of AES, DV, HZO, ITGR, OGN, PCRX and QRVO. Without a row in the new year a
    # member still listed was "new" from mid-February, and that one row replaced
    # everything stored; its dividends went too.
    old = sessions("2026-06-01", "2026-12-31")
    world.seed(pd.concat([bars(SYMS[1:], old), bars(["S000"], old[:100])]), "2026-12-31")
    ps.write_actions(pd.DataFrame({"Date": [old[5]], "Symbol": ["S000"], "Dividend": [0.5], "Split": [0.0]}), world.actions_file)
    days = sessions("2026-06-01", "2027-02-16")
    world.seed(bars(SYMS[1:], days[:-1]), "2027-02-12")
    world.yahoo = pd.concat([bars(SYMS[1:], days), bars(["S000"], old[:100]).tail(1)])
    world.run("2027-02-16")
    assert len(world.close("S000")) == 100
    assert len(ps.read_actions(world.actions_file, corrected=False)) == 1
    assert "2027-02-16" in world.close("S001")


def test_an_event_yahoo_applies_late_rewrites_the_whole_history(world):
    # The event is 12 sessions back and Yahoo has only now divided the closes
    # before it: most of the overlap agrees, its first sessions do not.
    days = sessions("2026-06-01", "2026-12-23")
    world.seed(bars(SYMS, days[:-1]), "2026-12-22")
    y = bars(SYMS, days)
    m = (y["Symbol"] == "S007") & (y["Date"] < days[-13])
    y.loc[m, ["High", "Low", "Close"]] *= 0.5
    world.yahoo = y
    world.run("2026-12-23")
    c = pd.Series(world.close("S007"))
    assert c.iloc[:-13].tolist() == [50.0 + i / 2 for i in range(len(days) - 13)]
    assert c.iloc[-13:].tolist() == [100.0 + i for i in range(len(days) - 13, len(days))]


def test_a_held_back_session_is_not_stored_through_a_new_symbol(world):
    # Yahoo is late with 23 Dec for all but a few; a stock that joined tonight is
    # fetched whole, and its 23 Dec row made that session the store's latest.
    days = sessions("2026-06-01", "2026-12-23")
    world.seed(bars(SYMS[1:], days[:-1]), "2026-12-22")
    world.yahoo = pd.concat([bars(SYMS[2:], days[:-1]), bars(SYMS[:2], days)])
    world.run("2026-12-23")
    assert ps.read_long(world.dir)["Date"].max() == days[-2]
    assert len(world.close("S000")) == len(days) - 1          # its history is kept
    # Yahoo catches up later that night: the backup run stores the session.
    world.yahoo = bars(SYMS, days)
    world.run("2026-12-23", hour=23)
    assert (ps.read_long(world.dir)["Date"] == days[-1]).sum() == 100


def test_a_session_held_back_earlier_is_still_held_when_a_later_one_is_stored(world):
    # 22 Dec 2026: Yahoo had 4 of 1,502 closes for a day while it had 23 Dec.
    days = sessions("2026-06-01", "2026-12-24")
    world.seed(bars(SYMS, days[:-3]), "2026-12-21")
    full = bars(SYMS, days)
    late = days[-3]
    world.yahoo = full[(full["Date"] != late) | full["Symbol"].isin(SYMS[:4])]
    world.run("2026-12-23")
    world.run("2026-12-24")
    n = ps.read_long(world.dir).groupby("Date").size()
    assert late not in n.index and n[days[-1]] == 100
    world.yahoo = full
    world.run("2026-12-24", hour=23)
    assert ps.read_long(world.dir).groupby("Date").size()[late] == 100


def test_the_backup_run_asks_again_for_a_member_missing_on_the_last_session(world):
    days = sessions("2026-06-01", "2026-12-23")
    world.seed(bars(SYMS, days[:-1]), "2026-12-22")
    world.yahoo = pd.concat([bars(SYMS[1:], days), bars(SYMS[:1], days[:-1])])
    world.run("2026-12-23")
    assert "2026-12-23" not in world.close("S000")
    world.yahoo = bars(SYMS, days)
    world.run("2026-12-23", hour=23)
    assert "2026-12-23" in world.close("S000")
    world.run("2026-12-23", hour=23)
    assert world.asked == []                                   # complete: nothing is asked


def test_an_outage_longer_than_the_overlap_leaves_no_gap(world):
    days = sessions("2026-06-01", "2026-12-23")
    world.seed(bars(SYMS, days[:-30]), days[-31])
    world.yahoo = bars(SYMS, days)
    world.run("2026-12-23")
    assert ps.read_long(world.dir)["Date"].nunique() == len(days)


def test_a_stock_that_just_left_the_index_keeps_its_prices(world):
    # MOS and ARE left on 23 Dec 2026 and traded that day; ours stopped on the 21st.
    days = sessions("2026-06-01", "2026-12-23")
    world.seed(bars([*SYMS, "LEFT", "GONE-B"], days[:-1]), "2026-12-22")
    (world.tmp / "membership.csv").write_text(
        "Symbol,Index,From,To\nLEFT,S&P 500,2020-01-01,2026-12-23\nGONE.B,S&P 500,2020-01-01,2026-10-01\n")
    world.yahoo = bars([*SYMS, "LEFT", "GONE-B"], days)
    world.run("2026-12-23")
    assert "2026-12-23" in world.close("LEFT") and "2026-12-23" not in world.close("GONE-B")


def test_rows_repeated_after_a_buyout_are_not_stored(world):
    # AES: 1 Dec's row again for 3 and 4 Dec 2026, two days after the buyout.
    days = sessions("2026-06-01", "2026-12-04")
    world.seed(bars(SYMS, days[:-2]), "2026-12-02")
    y = bars(SYMS, days)
    last = y[(y["Symbol"] == "S000") & (y["Date"] == days[-4])]
    y = y[(y["Symbol"] != "S000") | (y["Date"] <= days[-4])]
    ghosts = [last.assign(Date=d, Volume=last["Volume"] - 100) for d in days[-2:]]
    world.yahoo = pd.concat([y, *ghosts])
    world.run("2026-12-04")
    assert max(world.close("S000")) == "2026-12-02"            # stored before; nothing after
    assert "2026-12-04" in world.close("S001")


def test_a_recorded_split_left_unapplied_is_kept_on_file_until_replaced(world):
    days = sessions("2026-06-01", "2026-12-07")
    world.seed(bars(SYMS, days[:-1]), "2026-12-04")
    world.yahoo = bars(SYMS, days)
    world.actions = pd.DataFrame({"Date": [days[-1]], "Symbol": ["S005"], "Dividend": [0.0], "Split": [1.118]})
    world.run("2026-12-07")
    f = world.tmp / "unapplied.csv"
    assert f.read_text() == "Symbol,Date,Split\nS005,2026-12-07,1.118\n"
    y = bars(SYMS, days)
    y.loc[(y["Symbol"] == "S005") & (y["Date"] < days[-1]), ["High", "Low", "Close"]] /= 1.118
    world.yahoo = pd.concat([y, bars(SYMS, sessions("2026-12-08", "2026-12-08"), 300.0)])
    world.run("2026-12-08")
    assert f.read_text() == "Symbol,Date,Split\n"


def test_the_turn_of_the_year(world):
    # 31 Dec 2026 to 4 Jan 2027 at the workflow's two New York times.
    days = sessions("2025-12-01", "2027-01-05")
    upto = {d: [x for x in days if x <= pd.Timestamp(d)] for d in ("2026-12-30", "2026-12-31", "2027-01-04", "2027-01-05")}
    world.seed(bars(SYMS, upto["2026-12-30"]), "2026-12-30")
    world.yahoo = bars(SYMS, upto["2026-12-31"])
    world.run("2026-12-31")
    world.run("2027-01-01")                                    # holiday: nothing new
    assert world.asked == []
    y = bars(SYMS, upto["2027-01-04"])
    revised = (y["Symbol"] == "S009") & (y["Date"] == pd.Timestamp("2026-12-31"))
    y.loc[revised, "Volume"] = 5
    m = (y["Symbol"] == "S003") & (y["Date"] < pd.Timestamp("2027-01-04"))     # a split on the first session
    y.loc[m, ["High", "Low", "Close"]] /= 2
    world.yahoo = y
    world.run("2027-01-04")
    f = ps.files(world.dir)
    assert [p[-12:] for p in f["years"]] == ["2025.parquet", "2026.parquet"] and f["months"] == []
    assert [p[-18:] for p in f["days"]] == ["2027-01-04.parquet"]
    got = ps.read_long(world.dir)
    pd.testing.assert_frame_equal(got, ps.normalise(y))        # the revised 31 Dec row survives the roll-up
    world.yahoo = y
    world.run("2027-01-04", hour=23)
    assert world.asked == []


def test_benchmarks_keep_what_yahoo_leaves_out(monkeypatch, tmp_path):
    # 25 Dec 2026: Yahoo had no 24 Dec row for SPY, which it had served that afternoon.
    d = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"])
    old = pd.DataFrame({"SPY": [1.0, 2.0, 3.0], "^GSPC": [10.0, 20.0, 30.0], "SPY_TR": [0.9, 1.9, 3.0]}, index=d)
    new = pd.DataFrame({"SPY": [1.0, 2.0], "SPY_TR": [0.8, 2.0]}, index=d[:2])
    out = sp.merge_benchmarks(old, new)
    assert out["SPY"].tolist() == [1.0, 2.0, 3.0] and out["^GSPC"].tolist() == [10.0, 20.0, 30.0]
    assert out["SPY_TR"].tolist() == [0.8, 2.0, round(2.0 * 3.0 / 1.9, 4)]     # its return, on the new basis
    noise = pd.DataFrame({"SPY_TR": [0.9002, 1.9, 3.0, 3.1]}, index=[*d, pd.Timestamp("2026-12-28")])
    assert sp.merge_benchmarks(old, noise)["SPY_TR"].tolist() == [0.9, 1.9, 3.0, 3.1]
    whole = pd.DataFrame({"SPY_TR": [0.8, 1.8, 3.0]}, index=d)
    assert sp.merge_benchmarks(old, whole)["SPY_TR"].tolist() == [0.8, 1.8, 3.0]

    f = tmp_path / "b.csv"
    f.write_text("Date,SPY\n2026-12-24,3.0\n")
    monkeypatch.setattr(sp, "BENCHMARK_FILE", str(f))

    def down(*a):
        raise RuntimeError("no answer")
    monkeypatch.setattr(sp, "_download", down)
    sp.sync_benchmarks(d[-1].date())                           # a warning, not a stop
    assert f.read_text().endswith("2026-12-24,3.0\n")
    assert sp.benchmarks_current(d[-1].date()) and not sp.benchmarks_current(pd.Timestamp("2026-12-28").date())


def test_a_size_fund_without_the_newest_session_follows_its_index():
    d = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"])
    w = pd.DataFrame({"^SP400": [100.0, 110.0, 121.0], "^SP600": [10.0, 11.0, 12.0],
                      "IJH_TR": [50.0, 55.0, None], "IJR_TR": [5.0, 5.5, 6.25]}, index=d)
    out = sp.extend_size_funds(w)
    assert out["IJH_TR"].tolist() == [50.0, 55.0, 60.5]
    assert out["IJR_TR"].tolist() == [5.0, 5.5, 6.25]          # its own close is kept


def test_the_workflow_times_find_the_settled_session_in_both_seasons_and_on_a_half_day():
    utc = ZoneInfo("UTC")
    for when, want in [((2026, 7, 1, 22, 45), "2026-07-01"), ((2026, 7, 2, 1, 15), "2026-07-01"),
                       ((2026, 12, 23, 22, 45), "2026-12-23"), ((2026, 12, 24, 1, 15), "2026-12-23"),
                       ((2026, 12, 24, 19, 29), "2026-12-23"), ((2026, 12, 24, 19, 30), "2026-12-24"),
                       ((2026, 12, 25, 22, 45), "2026-12-24"), ((2027, 1, 1, 22, 45), "2026-12-31"),
                       ((2027, 1, 4, 22, 45), "2027-01-04")]:
        assert str(mt.last_downloadable_session(now=datetime(*when, tzinfo=utc))) == want, when
