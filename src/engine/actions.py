"""What the strategy would do at the next rebalance, from today's ranking.

A preview, not a prediction: it runs the strategy's own selection
(backtester._select_holdings: keep a holding while it ranks inside the buffer,
then fill from the top of the qualified list) and its own weighting
(apply_caps on an equal-weight book) on today's closes. The real orders are
struck at the rebalance close, so a name can still move in or out before then.
"""
from __future__ import annotations

from collections import Counter

from dataclasses import dataclass, field

import pandas as pd

from src.engine.backtester import _select_holdings, sector_slots
from src.engine.exit_watch import LEAVING, SELL, UNKNOWN, qualified_ranks
from src.engine.portfolio import apply_caps


@dataclass
class Plan:
    sells: list[str]
    buys: list[str]
    holds: list[str]
    next_in_line: list[str]
    # Already cash (bought out or stopped trading): their places are refilled.
    leaving: list[str] = field(default_factory=list)
    # No rule can be checked: they keep their places and nothing is said of them.
    not_judged: list[str] = field(default_factory=list)
    weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def plan_rebalance(
    rank_df: pd.DataFrame,
    holdings: list[str],
    *,
    top_n: int = 20,
    buffer_n: int = 40,
    stock_cap: float = 0.05,
    sector_cap: float = 0.40,
    spare: int = 4,
    standing: pd.Series | None = None,
    hold_cap: float | None = None,
    buy_weight: float | None = None,
    min_buy: float = 0.0,
    assessed: pd.DataFrame | None = None,
) -> Plan:
    """Sells, buys and holds if the rebalance were struck at today's close.

    `assessed` (exit_watch.assess on the same holdings) places the holdings the
    ranking does not list: one off the index is sold, one bought out is leaving,
    and one that cannot be judged keeps its place. So sells + leaving + holds +
    not judged are all the holdings, and buys fill exactly what is freed, while
    enough stocks qualify. Without it they are left out of the plan. Weights are the strategy's equal
    weight projected onto the stock and sector caps.
    """
    q = qualified_ranks(rank_df)
    # _select_holdings reads position in a best-first index; qualified_ranks is
    # already best first, so its index is the ranking.
    full_ranked = pd.Series(range(len(q), 0, -1), index=q.index, dtype=float)
    ranked = set(rank_df["Symbol"])
    status = {} if assessed is None or assessed.empty else dict(zip(assessed["Symbol"], assessed["status"]))
    leaving = [s for s in holdings if status.get(s) == LEAVING]
    not_judged = [s for s in holdings if status.get(s) == UNKNOWN]
    off_index = [s for s in holdings if status.get(s) == SELL and s not in ranked]
    aside = {*leaving, *not_judged}
    full_ranked = full_ranked[~full_ranked.index.isin(aside)]
    slots_all = top_n
    top_n = max(top_n - len(not_judged), 0)
    known = [s for s in holdings if s in ranked and s not in aside]
    sector_map = (rank_df.drop_duplicates("Symbol").set_index("Symbol")["Industry"].to_dict()
                  if "Industry" in rank_df.columns else {})
    # The same hard industry limit the backtest's selection applies.
    slots = sector_slots(slots_all, stock_cap, sector_cap) if sector_map else None
    new_book = _select_holdings(full_ranked, known, top_n, buffer_n,
                                sector_map=sector_map or None, max_per_sector=slots)
    sells = [s for s in known if s not in new_book] + off_index
    buys = [s for s in new_book if s not in known]
    holds = [s for s in known if s in new_book]
    in_book = set(new_book)
    filled = Counter(sector_map.get(s, "Other") for s in new_book)
    nxt = [s for s in q.index if s not in in_book and s not in aside
           and (slots is None or filled[sector_map.get(s, "Other")] < slots)][:spare]

    weights = pd.Series(dtype=float)
    if new_book:
        equal = pd.Series(1.0 / (len(new_book) + len(not_judged)), index=new_book)
        weights = apply_caps(equal, sector_map, sector_cap=sector_cap, stock_cap=stock_cap)
        # From the 30 Nov 2026 signal the record runs the six-monthly reset
        # (owner, 8 Nov 2026): between resets the plan strikes the record's
        # weights from the book as it stands (kept names keep their drift up to
        # `hold_cap`; each buy gets `buy_weight` from cash), so the plan
        # buys what the record buys. At a reset month the caller passes no
        # `standing`, and every name is equal weight as above.
        if hold_cap is not None and standing is not None:
            from src.engine.backtester import _fixed_buys, _let_winners_run
            if buy_weight is not None:
                weights = _fixed_buys(weights, standing, known, hold_cap, buy_weight,
                                      sector_map or None, sector_cap, min_buy)
                # A buy too small to make is not in the plan (Rule M).
                buys = [s for s in buys if s in weights.index]
            else:
                weights = _let_winners_run(weights, standing, known, hold_cap,
                                           sector_map or None, sector_cap)
    return Plan(sells=sells, buys=buys, holds=holds, next_in_line=nxt,
                leaving=leaving, not_judged=not_judged, weights=weights)


def standing_weights(book: pd.DataFrame, prices: pd.DataFrame | None) -> pd.Series | None:
    """The model book as it stands today: each name's struck weight carried from
    the last fill by its price, cash at 0% (the record's `_drift_holdings`)."""
    if book is None or book.empty or prices is None or prices.empty:
        return None
    fill = pd.to_datetime(book.attrs.get("fill_date"), errors="coerce")
    if pd.isna(fill):
        return None
    w = pd.to_numeric(book.set_index("Symbol")["Weight %"], errors="coerce").fillna(0.0) / 100.0
    px = prices.reindex(columns=w.index).ffill()
    at_fill, now = px.loc[:fill], px
    if at_fill.empty or now.empty:
        return None
    growth = (now.iloc[-1] / at_fill.iloc[-1]).where(lambda g: g.notna() & (g > 0), 1.0)
    value = w * growth
    total = float(value.sum()) + max(1.0 - float(w.sum()), 0.0)
    return value / total if total > 0 else None


def fixed_buy_weight(equity: pd.Series | None, reset_months, buy_size: float) -> float | None:
    """A new buy's weight today under the six-monthly reset: `buy_size` of the
    account at the last reset fill (the first session after the end of a reset
    month), over the account now. None without an equity curve."""
    eq = pd.Series(equity).dropna() if equity is not None else pd.Series(dtype=float)
    if eq.empty:
        return None
    eq.index = pd.DatetimeIndex(eq.index)
    months = set(reset_months or ())
    # By the month's last SESSION, not its last weekday: Good Friday closes 30 Mar
    # 2029, and that reset would have been missed.
    period = eq.index.to_period("M")
    starts = eq.index[1:][period[1:] != period[:-1]]
    fills = [d for d in starts if (d.to_period("M") - 1).month in months]
    base = float(eq.loc[fills[-1]]) if fills else float(eq.iloc[0])
    now = float(eq.iloc[-1])
    return buy_size * base / now if now > 0 else None
