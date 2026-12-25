"""What the price audit says about the store as a whole."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from scripts import audit_prices as ap
from scripts import sync_prices as sp

DAYS = pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"])


@pytest.fixture
def check(monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    syms = [f"S{i:02d}" for i in range(20)]
    (tmp_path / "data" / "universe.csv").write_text("Yahoo\n" + "\n".join(syms) + "\n")
    monkeypatch.setattr(ap, "ROOT", str(tmp_path))
    monkeypatch.setattr(sp, "BENCHMARK_FILE", str(tmp_path / "b.csv"))
    monkeypatch.setattr(sp, "UNAPPLIED_FILE", str(tmp_path / "u.csv"))
    monkeypatch.setattr(ap.ps, "active_corrections", lambda: pd.DataFrame(
        {"Symbol": ["IP"], "ExDate": pd.to_datetime(["2026-12-07"])}))
    pd.DataFrame({"SPY_TR": 1.0}, index=DAYS.rename("Date")).to_csv(tmp_path / "b.csv")
    long = pd.concat([pd.DataFrame({"Date": DAYS, "Symbol": s, "Close": 1.0}) for s in syms])

    def run(rows, day="2026-12-23"):
        now = datetime.combine(pd.Timestamp(day).date(), datetime.min.time(), ZoneInfo("America/New_York")).replace(hour=21)
        r = ap.store_findings(rows, now=now)
        return list(zip(r["Symbol"], r["Date"], r["Check"]))
    return run, long, tmp_path


def test_a_complete_store_has_no_finding(check):
    run, long, _ = check
    assert run(long) == [] and run(long, "2026-12-24") == []       # one session late is a warning in the sync


def test_a_missing_and_a_thin_session_are_named(check):
    run, long, _ = check
    assert run(long[long["Date"] != DAYS[2]]) == [("(store)", "2026-12-21", "session")]
    thin = long[(long["Date"] != DAYS[-1]) | long["Symbol"].isin(["S00", "S01"])]
    assert run(thin) == [("(store)", "2026-12-23", "session")]


def test_two_late_sessions_fail(check):
    run, long, tmp = check
    assert run(long, "2026-12-28") == [("(store)", "2026-12-23", "behind")]
    pd.DataFrame({"SPY_TR": 1.0}, index=DAYS[:3].rename("Date")).to_csv(tmp / "b.csv")
    assert run(long) == [("(benchmark)", "2026-12-21", "behind")]


def test_an_unapplied_split_fails_until_it_is_corrected(check):
    run, long, tmp = check
    (tmp / "u.csv").write_text("Symbol,Date,Split\nIP,2026-12-07,1.118\nXYZ,2026-12-22,1.3\n")
    assert run(long) == [("XYZ", "2026-12-22", "split")]
    assert {"behind", "split", "last"} <= set(ap.FAIL_ALWAYS) and "session" in ap.FAIL_RECENT
