"""The indices a long backtest can be run on, each point in time.

data/membership_history.json keeps the S&P 500, 400 and 600 timelines under
``indices``; the top level is the combined S&P 1500. The S&P 500's begins at
the Dec 2009 month end, the others' at Dec 2019 (docs/DATA_CORRECTNESS.md). An
index cannot be chosen for a month before its timeline begins.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.engine.membership import load_history_or_none, members_on  # noqa: F401

# key -> display name.
INDICES: dict[str, str] = {"sp500": "S&P 500", "sp400": "S&P 400", "sp600": "S&P 600", "sp1500": "S&P 1500"}
DEFAULT_INDEX = "sp500"


def _stored(full: dict[str, Any], key: str) -> dict[str, Any] | None:
    sub = (full.get("indices") or {}).get(key)
    if not sub or not sub.get("baseline"):
        return None
    baseline = dict(sub["baseline"])
    # A list that starts on the 1st (2010-01-01, 2016-04-01) also answers for the
    # month-end close before it: that close signals the first month's book.
    start = pd.Timestamp(baseline["date"])
    if start.day == 1:
        baseline["date"] = (start - pd.Timedelta(days=1)).date().isoformat()
    return {"schema_version": full.get("schema_version", 2), "index": key,
            "baseline": baseline, "changes": list(sub.get("changes") or []),
            "aliases": full.get("aliases") or {}}


def index_history(key: str, full: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """One index's membership timeline, in the form members_on() reads; None if not held."""
    full = full if full is not None else load_history_or_none()
    if not full:
        return None
    if key == "sp1500" and full.get("baseline"):
        return {**full, "index": key, "aliases": full.get("aliases") or {}}
    return _stored(full, key)


def first_month(history: dict[str, Any] | None) -> pd.Period | None:
    """The first whole month the timeline answers for."""
    if not history or not history.get("baseline"):
        return None
    start = pd.Timestamp(history["baseline"]["date"])
    month = start.to_period("M")
    return month if start.day == 1 else month + 1   # a list from the 31st serves the next month


def ever_members(history: dict[str, Any] | None) -> set[str]:
    """Every symbol the timeline ever lists, under its current ticker too."""
    if not history or not history.get("baseline"):
        return set()
    out = set(history["baseline"]["symbols"])
    for change in history.get("changes") or []:
        out |= set(change.get("added") or [])
    aliases = history.get("aliases") or {}
    return out | {aliases[s]["new_symbol"] for s in out if s in aliases}


def all_ever_members(full: dict[str, Any] | None = None) -> set[str]:
    """Every symbol any index (and the top-level S&P 1500 copy) ever listed."""
    full = full if full is not None else load_history_or_none()
    if not full:
        return set()
    out = ever_members(full)
    for key in (full.get("indices") or {}):
        out |= ever_members(_stored(full, key))
    return out

