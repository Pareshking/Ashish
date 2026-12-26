"""Market caps keep moving when Nasdaq's screener does not answer (Dec 2026)."""

import pandas as pd
import pytest

from scripts import sync_market_caps as mc

ACTIONS = pd.DataFrame({
    "Date": pd.to_datetime(["2026-12-07", "2026-12-18", "2026-12-18"]),
    "Symbol": ["AAA", "AAA", "SPIN"],
    "Dividend": [0.0, 0.0, 0.0],
    "Split": [2.0, 3.0, 1.118],     # the first is before the file's close
})


@pytest.fixture
def world(tmp_path, monkeypatch):
    out, uni = tmp_path / "market_caps.csv", tmp_path / "universe.csv"
    pd.DataFrame({"Yahoo": ["AAA", "SPIN", "NEW"]}).to_csv(uni, index=False)
    pd.DataFrame({"Symbol": ["AAA", "SPIN"], "Shares": [100.0, 50.0], "Close": [30.0, 10.0],
                  "MarketCap": [3000.0, 500.0], "AsOf": "2026-12-16", "Source": "nasdaq"}).to_csv(out, index=False)
    monkeypatch.setattr(mc, "OUT", str(out))
    monkeypatch.setattr(mc, "UNIVERSE", str(uni))
    monkeypatch.setattr(mc.ps, "read_actions", lambda: ACTIONS)
    monkeypatch.setattr(mc, "yahoo_shares", lambda syms: pd.Series({s: 7.0 for s in syms}))

    def prices(day):
        monkeypatch.setattr(mc.ps, "read_long", lambda start: pd.DataFrame({
            "Date": pd.Timestamp(day), "Symbol": ["AAA", "SPIN", "NEW"], "Close": [11.0, 9.0, 5.0]}))
    prices("2026-12-23")

    def down(*a, **k):
        raise mc.nasdaq.NasdaqUnavailable("timed out")
    monkeypatch.setattr(mc.nasdaq, "get_json", down)
    return out, prices


def test_nasdaq_down_carries_shares_at_the_new_close(world):
    out, _ = world
    assert mc.main() == 0
    d = pd.read_csv(out).set_index("Symbol")
    assert d.at["AAA", "MarketCap"] == 300 * 11      # the 3-for-1 after the file, not the older 2-for-1
    assert d.at["SPIN", "MarketCap"] == 50 * 9       # a spin-off is not a split
    assert d.at["NEW", "MarketCap"] == 7 * 5 and d.at["NEW", "Source"] == "yahoo"
    assert set(d["AsOf"]) == {"2026-12-23"}
    assert d.at["AAA", "Source"] == "carried" and d.at["AAA", "SharesAsOf"] == "2026-12-16"


def test_a_split_is_applied_once_over_many_nights(world):
    out, prices = world
    mc.main()
    prices("2026-12-24")
    mc.main()
    d = pd.read_csv(out).set_index("Symbol")
    assert d.at["AAA", "Shares"] == 300 and d.at["AAA", "SharesAsOf"] == "2026-12-16"


def test_counts_carried_too_long_fail_the_step(world):
    out, prices = world
    prices("2027-02-01")
    assert mc.main() == 1
    assert set(pd.read_csv(out)["AsOf"]) == {"2027-02-01"}   # still written


def test_nasdaq_answering_is_used(world, monkeypatch):
    out, _ = world
    monkeypatch.setattr(mc, "nasdaq_shares", lambda: pd.Series({"AAA": 310.0, "SPIN": 51.0}))
    assert mc.main() == 0
    d = pd.read_csv(out).set_index("Symbol")
    assert d.at["AAA", "Source"] == "nasdaq" and d.at["AAA", "SharesAsOf"] == "2026-12-23"


def test_a_member_nasdaq_leaves_out_keeps_its_last_count(world, monkeypatch):
    # Half an answer sent the rest to Yahoo, which counts one share class of
    # dual-class companies (27 members more than 10% off on 24 Dec 2026).
    out, _ = world
    monkeypatch.setattr(mc, "nasdaq_shares", lambda: pd.Series({"AAA": 310.0}))
    assert mc.main() == 0
    d = pd.read_csv(out).set_index("Symbol")
    assert (d.at["SPIN", "Shares"], d.at["SPIN", "Source"], d.at["SPIN", "SharesAsOf"]) == (50, "carried", "2026-12-16")
    assert d.at["NEW", "Source"] == "yahoo"


def test_yahoo_silent_for_a_member_nasdaq_never_has_leaves_no_blank(world, monkeypatch):
    out, _ = world
    monkeypatch.setattr(mc, "nasdaq_shares", lambda: pd.Series({"AAA": 310.0, "SPIN": 51.0}))
    mc.main()
    monkeypatch.setattr(mc, "yahoo_shares", lambda syms: pd.Series(dtype=float))
    assert mc.main() == 0
    d = pd.read_csv(out).set_index("Symbol")
    assert d.at["NEW", "Shares"] == 7 and d.at["NEW", "Source"] == "carried"


SNDK = pd.DataFrame({"Symbol": ["SNDK"], "Split": [8.0], "Date": pd.to_datetime(["2026-11-20"]), "Dividend": [0.0]})


@pytest.mark.parametrize("nasdaq, ours, yahoo, want", [
    (142.3, 1138.4, 142.3, 1138.4),      # Nasdaq a day late: the restated count stands
    (1280.7, 1138.4, 1138.4, 1138.4),    # nine for one, against our own right count
    (1280.6, 1280.6, 1138.3, 1138.3),    # nine for one, already ours: Yahoo shows it
    (1138.4, 1138.4, 1138.4, None),      # right: untouched
    (1280.6, 1280.6, 1280.6, None),      # Yahoo agrees with it: untouched
    (1200.0, 1138.4, 1138.4, None),      # a buyback or issue is not a split fault
])
def test_nasdaqs_count_around_a_split(monkeypatch, nasdaq, ours, yahoo, want):
    monkeypatch.setattr(mc, "yahoo_shares", lambda syms: pd.Series({"SNDK": yahoo}))
    got = mc.after_split(pd.Series({"SNDK": nasdaq}), pd.Series({"SNDK": ours}), SNDK)
    assert got.empty if want is None else got["SNDK"] == pytest.approx(want, rel=1e-3)


def test_a_split_known_the_night_before_is_applied_once():
    """19 Nov 2026: the close was restated for a split dated 20 Nov."""
    file = pd.DataFrame({"Symbol": ["SNDK"], "Shares": [142.3], "Close": [776.0], "AsOf": ["2026-11-18"]})
    closes = pd.DataFrame({"Symbol": "SNDK", "Date": pd.to_datetime(["2026-11-18", "2026-11-19"]), "Close": [97.0, 94.4]})
    first = mc.carried_shares(file, SNDK, closes)
    assert first.at["SNDK", "Shares"] == pytest.approx(142.3 * 8)
    file = pd.DataFrame({"Symbol": ["SNDK"], "Shares": [142.3 * 8], "Close": [94.4], "AsOf": ["2026-11-19"]})
    assert mc.carried_shares(file, SNDK, closes).at["SNDK", "Shares"] == pytest.approx(142.3 * 8)
