"""Forward shadow of J6, the plain six-month momentum book, beside the live book.

    python scripts/update_shadow_j6.py

Owner, 26 Dec 2026: "Yes" to tracking it from January. J6 (docs/MOMENTUM_PREREG.md,
stage 13; Jegadeesh & Titman's six-month/six-month case): at each month-end the tenth
of the S&P 500 with the best six-month return to a week before, at equal weight, takes
the place of the sixth of the book bought six months earlier. About 130 stocks.

The ranking and the book-keeping are the study's own code. The book is started six months before
the record so that every sixth is a real one by its first month. Recorded in
data/shadow_j6.json, never traded. Months before January 2027 are replays.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts import research_half_century as C  # noqa: E402
from scripts.research_published import simulate  # noqa: E402
from scripts.update_shadow_s2 import settle  # noqa: E402
from src.engine import systems  # noqa: E402
from src.engine.extra_universe import SYSTEM_750  # noqa: E402
from src.engine.membership import members_on  # noqa: E402
from src.engine.track_record import TRACK_RECORD_CONFIG, calendar_month_returns  # noqa: E402
from src.loaders import price_source  # noqa: E402
from src.loaders.indices_loader import fetch_indices_data  # noqa: E402

RECORD = os.path.join(ROOT, "data", "track_record.json")
OUT = os.path.join(ROOT, "data", "shadow_j6.json")
LIVE_FROM = "2027-01"
TRANCHES = 6


def j6_returns(close: pd.DataFrame, membership: dict, first_month: pd.Period, cost_bps: float) -> pd.Series:
    """Calendar-month returns of the book from ``first_month`` on; signals only at the end of a
    month whose next session is on file."""
    idx = close.index
    sig = C.Signals({"close": close, "split_close": close.iloc[:, :1], "volume": close.iloc[:, :1], "spy": close.iloc[:, 0],
                     "sector_map": {}, "membership": None}, {"ff3_d": pd.DataFrame({"RF": 0.0}, idx), "ff3_m": None}, 0)
    rows = [int(r) for m, r in sig.rows.items() if m >= first_month - 1 - TRANCHES and int(r) + 1 < len(idx)]
    sig.member = {}
    for i in rows:
        mem = members_on(membership, idx[i].date(), canonical=True)
        if not mem:
            raise RuntimeError(f"no member list on {idx[i].date()}")
        sig.member[i] = np.asarray(close.columns.isin(list(mem)))
    net, _log = simulate(sig.J6, rows, sig.ret, len(idx) - 1, cost_bps, TRANCHES)
    curve = pd.Series(np.r_[1.0, np.cumprod(1 + net)], idx[rows[0] + 1:])
    out = calendar_month_returns(curve)
    return out[out.index >= first_month]


def main() -> int:
    logging.disable(logging.WARNING)
    rec = json.load(open(RECORD))
    _frames, deep = price_source.load(fetch_indices_data()["Symbol"].tolist())
    start = systems.inception(SYSTEM_750)
    deep = deep.loc[deep.index >= (start - 24).start_time]
    book = j6_returns(deep, systems.membership_for(SYSTEM_750), start, TRACK_RECORD_CONFIG["cost_bps"])
    old = json.load(open(OUT)) if os.path.exists(OUT) else {"months": {}, "log": []}
    out = {"description": "J6 forward shadow (docs/MOMENTUM_PREREG.md stage 13): recorded, not traded",
           "rule": "top tenth of the S&P 500 by six-month return to a week before the signal, equal weight; "
                   "a sixth of the book replaced each month",
           "live_from": LIVE_FROM, "months": {}, "log": list(old.get("log") or [])}
    struck = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for key in sorted(rec["months"]):
        p = pd.Period(key, "M")
        if p not in book.index:
            print(f"✗ the replay has no {key}")
            return 1
        m = rec["months"][key]
        row = {"j6_book": round(float(book.loc[p]), 6), "live_book": m["strategy"], "benchmark": m["benchmark"],
               "replayed": key < LIVE_FROM}
        out["months"][key] = settle(key, row, (old.get("months") or {}).get(key), out["log"], struck,
                                    figure="j6_book", record="live_book")
        print(f"  {key}  live {m['strategy']:+.2%}  J6 {out['months'][key]['j6_book']:+.2%}  S&P 500 {m['benchmark']:+.2%}")
    out["totals"] = {k: round(math.prod(1 + r[k] for r in out["months"].values()) - 1, 6)
                     for k in ("live_book", "j6_book", "benchmark")}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    t = out["totals"]
    print(f"✓ live {t['live_book']:+.2%}, J6 {t['j6_book']:+.2%}, S&P 500 {t['benchmark']:+.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
