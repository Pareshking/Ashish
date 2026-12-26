"""From the month's last close to the next session's, the list is final and waits for its
fill: the pages must not say "if the month ended today" on the days the trades are placed."""

import pandas as pd

from src.ui.views import actions_view as av
from src.ui.views import dashboard_view as dv

T = pd.Timestamp


def test_final_only_on_the_checks_own_close():
    check, fill = av.next_rebalance(T("2026-12-31"))
    assert (check, fill) == (T("2026-12-31"), T("2027-01-04"))
    assert av.signal_is_final(T("2026-12-31"), check)
    for day in ("2026-12-30", "2027-01-04"):
        assert not av.signal_is_final(T(day), av.next_rebalance(T(day))[0])


def test_the_note_names_the_ranking_day_and_today():
    a = av.trade_note(T("2026-12-31"), T("2027-01-04"), T("2027-01-02"))
    b = av.trade_note(T("2026-12-31"), T("2027-01-04"), T("2027-01-04"))
    assert a == "at the close · ranked on the 31 Dec close"
    assert b == "today, at the close · ranked on the 31 Dec close"


def test_dashboard_headline_before_and_after_the_month_closes():
    before = dv.headline_parts(0.02, 0.03, 2, 6, T("2026-12-31"))
    after = dv.headline_parts(0.02, 0.03, 2, 6, T("2026-12-31"), ["AES"], fill=T("2027-01-04"))
    assert "this month" in before[0] and "if the month ended today" in before[1]
    assert after[0] == "The book rose 2.0% in December; the S&P 500 rose 3.0%"
    assert after[1] == ("6 holdings to sell; AES is leaving without a sale; the trades fill at the close of "
                        "Mon 4 Jan, ranked on the 31 Dec close.")
