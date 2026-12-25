"""Forward shadows of F2, the size-weighted book, beside the live book.

    python scripts/update_shadow_f2.py

Two books, one ledger each:

- data/shadow_f2.json (owner, 11 Nov 2026): twice-a-year resets, as below.
- data/shadow_f2_monthly.json (owner, 25 Dec 2026, "Keep, track monthly"): the
  same targets, but every holding goes back to its target every month. This is
  the version the study measured at 16.92% a year; the first is stage 4's F2d.
  The two are the same book up to the 30 Nov 2026 signal, before which the live
  rules reset monthly too, so they part in December 2026. That month was nearly
  over when this began: evidence starts in January 2027.

F2 (docs/MOMENTUM_PREREG.md, stage 3): the record's pinned configuration
(track_record.TRACK_RECORD_CONFIG, every forward-dated rule included, so from
the 30 Nov 2026 signal its holdings drift, winners run to 15% and weights reset
in March and September as the live book's do), with each holding's target
weight in proportion to its 63-session mean traded value (split-adjusted close
x volume) instead of equal, stock cap 15%, sector cap 40%.

Recorded, never traded. Stage 3's verdict was inconclusive (ahead on every
check but turnover). Months before Nov 2026 are replays and marked so; only
later months count as evidence.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.research_prereg import traded_value  # noqa: E402
from scripts.update_shadow_s2 import settle  # noqa: E402
from src.engine import systems  # noqa: E402
from src.engine.backtester import run_backtest  # noqa: E402
from src.engine.extra_universe import SYSTEM_750  # noqa: E402
from src.engine.model_record import record_sector_map  # noqa: E402
from src.engine.track_record import TRACK_RECORD_CONFIG, calendar_month_returns, months_to_cover  # noqa: E402
from src.loaders import benchmark_store, price_source  # noqa: E402
from src.loaders import price_store as ps  # noqa: E402
from src.loaders.indices_loader import fetch_indices_data  # noqa: E402

RECORD = os.path.join(ROOT, "data", "track_record.json")
# file, first month that counts as evidence, True = back to target every month
BOOKS = (
    ("shadow_f2.json", "2026-11", False),
    ("shadow_f2_monthly.json", "2027-01", True),
)
RULES = {
    False: "the record's configuration with traded-value target weights (63 sessions), stock cap 15%",
    True: "the record's configuration with traded-value target weights (63 sessions), stock cap 15%, "
          "every holding back to its target every month",
}


def holding_rules(cfg: dict, monthly: bool) -> dict:
    """The live book's rules between resets, or none of them (a monthly reset)."""
    if monthly:
        return {}
    return dict(hold_cap=cfg.get("hold_cap"), hold_cap_from=cfg.get("hold_cap_from"),
                buy_size=cfg.get("buy_size"),
                weight_reset_months=tuple(cfg.get("weight_reset_months") or ()) or None,
                min_buy=cfg.get("min_buy"), min_buy_from=cfg.get("min_buy_from"))


def f2_books() -> dict[bool, pd.Series]:
    syms = fetch_indices_data()["Symbol"].tolist()
    _frames, deep = price_source.load(syms)
    start = systems.inception(SYSTEM_750)
    deep = deep.loc[deep.index >= (start - 24).start_time]
    w = ps.read_wide(["Close", "Volume"], start=str(deep.index[0].date()), symbols=list(deep.columns))
    size = traded_value(w["Close"].reindex(index=deep.index, columns=deep.columns),
                        w["Volume"].reindex(index=deep.index, columns=deep.columns))
    as_of = pd.Timestamp(deep.index[-1])
    months = max(months_to_cover(as_of, start), 1)
    from src.core.config import BENCHMARK_SYMBOL
    bench = benchmark_store.history("max", BENCHMARK_SYMBOL).loc[:as_of]
    cfg = TRACK_RECORD_CONFIG
    return {monthly: calendar_month_returns(run_backtest(
        f"shadow_f2_{as_of:%Y%m%d}_{months}{'_monthly' if monthly else ''}", deep,
        top_n=cfg["top_n"], rebal_freq=cfg["rebal_freq"], ema_period=cfg["ema_period"],
        high_pct=cfg["high_pct"], weight_method="Traded Value", _research_size=size,
        config_weights=cfg["config_weights"], cost_bps=cfg["cost_bps"], buffer_n=cfg["buffer_n"],
        members_only_scoring_from=cfg.get("members_only_scoring_from"),
        ema_warmup_from=cfg.get("ema_warmup_from"), pinned_from=cfg.get("pinned_from"),
        gap_hold_from=cfg.get("gap_hold_from"), **holding_rules(cfg, monthly),
        stock_cap=0.15, sector_cap=cfg["sector_cap"],
        sector_map=record_sector_map(deep.columns), _benchmark_close=bench,
        backtest_months=months, _membership=systems.membership_for(SYSTEM_750), stateful_history=True,
        history_start=start.start_time, research_label="F2 monthly" if monthly else "F2",
    )["equity_curve"]) for _f, _from, monthly in BOOKS}


def write(rec: dict, book: pd.Series, name: str, live_from: str, rule: str) -> bool:
    path = os.path.join(ROOT, "data", name)
    old = json.load(open(path)) if os.path.exists(path) else {"months": {}, "log": []}
    out = {"description": "F2 forward shadow (docs/MOMENTUM_PREREG.md stage 3): recorded, not traded",
           "rule": rule, "live_from": live_from, "months": {}, "log": list(old.get("log") or [])}
    struck = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for key in sorted(rec["months"]):
        p = pd.Period(key, "M")
        if p not in book.index:
            print(f"✗ {name}: the replay has no {key}")
            return False
        row = {"f2_book": round(float(book.loc[p]), 6), "live_book": rec["months"][key]["strategy"],
               "benchmark": rec["months"][key]["benchmark"], "replayed": key < live_from}
        out["months"][key] = settle(key, row, (old.get("months") or {}).get(key), out["log"], struck,
                                    figure="f2_book", record="live_book")
    tot = lambda f: math.prod(1 + r[f] for r in out["months"].values()) - 1  # noqa: E731
    out["totals"] = {k: round(tot(k), 6) for k in ("live_book", "f2_book", "benchmark")}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    for k, r in out["months"].items():
        print(f"  {k}  live {r['live_book']:+.2%}  F2 {r['f2_book']:+.2%}  S&P 500 {r['benchmark']:+.2%}")
    t = out["totals"]
    print(f"✓ {name}: live {t['live_book']:+.2%}, F2 {t['f2_book']:+.2%}, S&P 500 {t['benchmark']:+.2%}")
    return True


def main() -> int:
    logging.disable(logging.WARNING)
    rec = json.load(open(RECORD))
    books = f2_books()
    ok = [write(rec, books[monthly], name, live_from, RULES[monthly]) for name, live_from, monthly in BOOKS]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
