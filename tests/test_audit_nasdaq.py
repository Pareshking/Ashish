import pandas as pd

from scripts.audit_nasdaq import compare

DAYS = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])


def _s(*v):
    return pd.Series(v, index=DAYS, dtype=float)


def test_a_split_after_a_former_member_left_is_not_a_disagreement():
    ours, theirs = _s(1.0, 1.1, 1.2), _s(10.0, 11.0, 12.0)
    assert compare(ours, theirs, former=True)["within"] == 3
    assert compare(ours, theirs)["within"] == 0            # a current member's is ours to fix


def test_an_event_inside_a_former_members_history_still_disagrees():
    assert compare(_s(2.0, 1.1, 1.2), _s(10.0, 11.0, 12.0), former=True)["within"] == 2
