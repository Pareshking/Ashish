"""Ask for a data/delistings.csv row the night a held stock stops trading.

Run after the nightly price sync. For each stock in the model book it looks at
the stored closes and the index list, and reports:

  * no close for MISSING or more sessions: bought out, delisted, or a hole in
    our prices;
  * a last row that repeats the session before (same close, volume within
    0.1%): Yahoo invents such rows after a buyout (AES, 3 and 4 Dec 2026);
  * off our index list: said, not failed. It is sold at the next rebalance.

A stock with a row in data/delistings.csv is settled, and passes. Exit 1 on
either of the first two, so the workflow's last step fails the run and the
failure alert opens an issue. AES closed on 2 Dec 2026 and nothing said so until
the owner saw the Actions page on 25 Dec.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.engine.exit_watch import left_index_on  # noqa: E402
from src.engine.membership import members_on  # noqa: E402
from src.loaders import delistings  # noqa: E402

MISSING = 2
SAME_VOLUME = 0.001
ASK = "If it was bought out or delisted, add its row to data/delistings.csv, with the evidence."


def findings(held, close: pd.DataFrame, volume: pd.DataFrame, membership: dict | None,
             path=None) -> list[tuple[str, str]]:
    """(level, message) per open question; level "warning" fails the run."""
    as_of = close.index[-1]
    settled = delistings.closed_by(as_of, path)
    members = members_on(membership, as_of.date(), canonical=True) if membership else None
    out = []
    for s in sorted(set(held) - settled):
        c = close[s].dropna() if s in close.columns else pd.Series(dtype=float)
        if c.empty:
            out.append(("warning", f"{s} is held and has no stored close. {ASK}"))
            continue
        behind = int((close.index > c.index[-1]).sum())
        if behind >= MISSING:
            out.append(("warning", f"{s} is held and has had no close for {behind} sessions "
                                   f"(last {c.index[-1].date()}). {ASK}"))
        elif len(c) > 1 and s in volume.columns:
            v = volume[s].reindex(c.index[-2:])
            if c.iloc[-1] == c.iloc[-2] and v.iloc[0] > 0 and abs(v.iloc[1] / v.iloc[0] - 1) < SAME_VOLUME:
                out.append(("warning", f"{s} is held and its row for {c.index[-1].date()} repeats the session "
                                       f"before (close and volume): it may have stopped trading. {ASK}"))
        if members is not None and s not in members:
            left = left_index_on(membership, s)
            out.append(("notice", f"{s} is held and is off our index list"
                                  + (f" since {left.date()}" if left is not None else "")
                                  + ": the next rebalance sells it."))
    return out


def main() -> int:
    from scripts.update_track_record import replay
    from src.engine import systems
    from src.engine.extra_universe import SYSTEM_750
    from src.loaders import price_store as ps

    result, as_of = replay()
    book = result.get("live_book") if result else None
    if book is None or book.empty:
        print("::warning::no model book to check")
        return 1
    held = book["Symbol"].astype(str).tolist()
    start = str((as_of - pd.Timedelta(days=45)).date())
    # The whole store's sessions, not the held stocks' own.
    w = ps.read_wide(["Close", "Volume"], start=start)
    sessions = w["Close"].dropna(how="all").index
    found = findings(held, w["Close"].loc[sessions], w["Volume"].loc[sessions],
                     systems.membership_for(SYSTEM_750))
    for level, text in found:
        print(f"::{level}::{text}")
    print(f"{len(held)} held stocks checked to {sessions[-1].date()}: {len(found)} finding(s)")
    return 1 if any(level == "warning" for level, _ in found) else 0


if __name__ == "__main__":
    raise SystemExit(main())
