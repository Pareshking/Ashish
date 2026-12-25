"""How close each holding is to the rules that sell it.

The strategy sells a holding at a rebalance when any of three rules breaks
(backtester._exit_reason, in the order they bind):

1. it ranks past the buffer -- counted among the stocks that pass BOTH
   filters, the same `full_ranked` the backtest selects from, not the
   Screener's overall rank;
2. it closes below its 50-day EMA;
3. it closes more than 20% below its 52-week high.

Before those, from the 31 Dec 2026 signal: a price held in place by an agreed cash
takeover (filters.pinned_by_deal).

This module reads today's ranking table and says, for each holding, how much
room is left on each rule. It changes nothing and predicts nothing: a rule
broken today sells only if it is still broken at the next rebalance.

A holding the ranking does not list is one of four different things, and
`unranked` says which from the data: bought out or delisted (LEAVING: already
cash), off the index but trading (SELL: the engine sells it at the next
rebalance), a gap in its prices or too short a history, or a stock this site
does not cover (both UNKNOWN, "Not judged"). Lumped together as "Not ranked",
they left the Actions counts one short of the book (AES, Dec 2026).
"""
from __future__ import annotations

import re

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.engine.calendar_momentum import ANCHOR_STALENESS_LIMIT
from src.engine.membership import members_on
from src.loaders import delistings

# A holding is flagged "watch" inside these margins.
WATCH_RANK_PLACES = 9      # within 9 places of the buffer
WATCH_EMA_CUSHION = 0.03   # price within 3% of its 50-day EMA
WATCH_HIGH_CUSHION = 0.05  # price within 5% of the -20% line

# With no close for more than this many sessions a stock has stopped trading;
# fewer is a gap in the data. The limit the backtest and the price source use.
GAP_SESSIONS = ANCHOR_STALENESS_LIMIT

SELL, WATCH, CLEAR, UNKNOWN, LEAVING = "sell", "watch", "clear", "unknown", "leaving"
STATUS_LABEL = {
    LEAVING: "Leaving",
    SELL: "Sold if unchanged",
    WATCH: "Watch",
    CLEAR: "Clear",
    UNKNOWN: "Not judged",
}


@dataclass(frozen=True)
class Rules:
    buffer_n: int = 40
    high_pct: float = 0.80


def _flag(series: pd.Series | None, index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)
    return series.map(lambda v: str(v).strip().lower() in ("true", "1", "yes", "✓", "y")
                      if not isinstance(v, (bool, np.bool_)) else bool(v)).astype(bool)


def qualified_ranks(rank_df: pd.DataFrame) -> pd.Series:
    """Position among the stocks the strategy may hold, best first (1-based)."""
    ema = _flag(rank_df.get("Above 50 EMA"), rank_df.index)
    near = _flag(rank_df.get("Near 52W High"), rank_df.index)
    pinned = _flag(rank_df.get("Deal Pinned"), rank_df.index)
    passing = rank_df[ema & near & ~pinned].copy()
    passing["_r"] = pd.to_numeric(passing.get("Rank"), errors="coerce")
    passing = passing.sort_values("_r", na_position="last")
    return pd.Series(range(1, len(passing) + 1), index=passing["Symbol"].to_numpy())


def _d(day) -> str:
    return f"{pd.Timestamp(day):%-d %b}"


def left_index_on(membership: dict | None, symbol: str) -> pd.Timestamp | None:
    """When our list last dropped ``symbol`` (it can lag the index by days)."""
    days = [c["date"] for c in (membership or {}).get("changes") or [] if symbol in (c.get("removed") or [])]
    return pd.Timestamp(max(days)) if days else None


def unranked(symbol: str, prices: pd.DataFrame | None, membership: dict | None = None,
             in_ranking: bool = False) -> tuple[str, str] | None:
    """(status, why) for a holding no rule can be checked for; None if one can.

    ``prices`` is the deep adjusted close, which keeps former members.
    """
    if prices is None or not len(prices):
        return None if in_ranking else (UNKNOWN, "not in the ranked universe")
    as_of = pd.Timestamp(prices.index[-1])
    gone = delistings.terms(symbol, as_of)
    if gone is not None:
        cash = gone["CashPerShare"]
        if pd.notna(cash):
            return LEAVING, f"bought out for ${cash:,.2f} a share in cash on {_d(gone['Closed'])}; held as cash since"
        return LEAVING, (f"stopped trading after {_d(gone['LastTrade'])}; "
                         "held as cash at its last price since")
    members = members_on(membership, as_of.date(), canonical=True) if membership else None
    name = {"sp500": "S&P 500", "sp400": "S&P 400", "sp600": "S&P 600"}.get(
        str((membership or {}).get("index")), "index")
    outside = f"not in the {name}, so the strategy does not rank it"
    seen = np.flatnonzero(prices[symbol].notna().to_numpy()) if symbol in prices.columns else []
    if not len(seen):
        if in_ranking:
            return None
        return UNKNOWN, outside if members is not None and symbol not in members else "no prices for it here"
    last, behind = prices.index[seen[-1]], len(prices) - 1 - int(seen[-1])
    if behind > GAP_SESSIONS:
        return LEAVING, (f"no price since {_d(last)}: bought out, delisted, or missing from our data; "
                         "carried at that price")
    left = left_index_on(membership, symbol)
    off = members is not None and symbol not in members and left is not None
    if behind and not off:
        return UNKNOWN, (f"no price since {_d(last)}: judged on that close at the check; "
                         f"sold if missing for more than {GAP_SESSIONS} sessions by then")
    if in_ranking:
        return None
    if members is None:
        return UNKNOWN, "not in the ranked universe"
    if symbol not in members:
        if left is None:
            return UNKNOWN, outside
        return SELL, (f"no longer in the {name} (off our list since {_d(left)})"
                      + (f"; no price since {_d(last)}" if behind else ""))
    return UNKNOWN, f"too little price history to rank ({len(seen)} sessions)"


def assess(rank_df: pd.DataFrame, symbols: list[str], rules: Rules = Rules(), *,
           prices: pd.DataFrame | None = None, membership: dict | None = None) -> pd.DataFrame:
    """One row per holding with its room on each rule and a status.

    Cushions are fractions of today's price: how far it can fall before it
    crosses that line, with the line held where it is today. A negative
    cushion means the rule is already broken. Symbols no rule can be checked
    for get their status from `unranked`, which needs the deep closes and the
    index's timeline to say more than "not in the ranked universe".
    """
    by_sym = rank_df.drop_duplicates("Symbol").set_index("Symbol")
    qrank = qualified_ranks(rank_df)
    ema_ok = _flag(by_sym.get("Above 50 EMA"), by_sym.index)
    near_ok = _flag(by_sym.get("Near 52W High"), by_sym.index)
    pinned = _flag(by_sym.get("Deal Pinned"), by_sym.index)
    rows = []
    for sym in symbols:
        other = unranked(sym, prices, membership, in_ranking=sym in by_sym.index)
        if other is not None:
            rows.append({"Symbol": sym, "Industry": by_sym["Industry"].get(sym) if "Industry" in by_sym else None,
                         "status": other[0], "why": other[1]})
            continue
        r = by_sym.loc[sym]
        ema_pct = pd.to_numeric(r.get("% 50 EMA"), errors="coerce")
        hi_pct = pd.to_numeric(r.get("% High"), errors="coerce")
        # "% 50 EMA" is price vs EMA in percent (+2.4 = 2.4% above); the fall
        # that reaches the EMA is 1 - EMA/price.
        ema_c = np.nan if pd.isna(ema_pct) else 1 - 1 / (1 + ema_pct / 100)
        # "% High" is price vs the 52-week high in percent (-5 = 5% below);
        # the fall that reaches high_pct of the high is 1 - high_pct*high/price.
        hi_c = np.nan if pd.isna(hi_pct) else 1 - rules.high_pct / (1 + hi_pct / 100)
        q = qrank.get(sym)
        room = None if q is None else rules.buffer_n - int(q)
        e_ok, n_ok = bool(ema_ok.get(sym, False)), bool(near_ok.get(sym, False))

        broken, close = [], []
        if bool(pinned.get(sym, False)):
            broken.append("an agreed takeover holds its price, so it has no momentum to follow")
        if not e_ok:
            broken.append(f"{abs(ema_pct):.1f}% below its 50D EMA" if pd.notna(ema_pct)
                          else "below its 50D EMA")
        if not n_ok:
            broken.append(f"more than {(1 - rules.high_pct):.0%} below its 52-week high")
        if e_ok and n_ok and room is not None and room < 0:
            broken.append(f"ranks #{q} of the qualified, past the top {rules.buffer_n}")
        if broken:
            status, why = SELL, "; ".join(broken)
        else:
            if room is not None and room <= WATCH_RANK_PLACES:
                close.append(f"#{q} · {room} places from the buffer")
            if pd.notna(ema_c) and ema_c < WATCH_EMA_CUSHION:
                # The fall that reaches the EMA, the same figure as the cushion
                # beside it (it read "2.9% above" next to "2.8% cushion"; F8).
                close.append(f"can fall {ema_c * 100:.1f}% to its 50D EMA")
            if pd.notna(hi_c) and hi_c < WATCH_HIGH_CUSHION:
                close.append(f"can fall {hi_c * 100:.1f}% to the −{(1 - rules.high_pct):.0%} line")
            status, why = (WATCH, "; ".join(close)) if close else (CLEAR, "")
        rows.append({
            "Symbol": sym, "Industry": r.get("Industry"), "Rank": r.get("Rank"),
            "Qualified rank": q, "Rank room": room,
            "vs 50 EMA %": ema_pct, "EMA cushion": ema_c, "EMA ok": e_ok,
            "vs 52W high %": hi_pct, "High cushion": hi_c, "High ok": n_ok,
            "status": status, "why": why,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if out["Industry"].isna().any():
        from src.loaders import former_members

        # A former member keeps the sector it last had on our lists.
        labels = former_members.industry_for(out.loc[out["Industry"].isna(), "Symbol"])
        out["Industry"] = [labels.get(s, "") if pd.isna(i) else i for s, i in zip(out["Symbol"], out["Industry"])]
        out["Industry"] = out["Industry"].replace("Other", "")
    for col in ("Rank", "Qualified rank", "Rank room", "vs 50 EMA %", "EMA cushion", "EMA ok",
                "vs 52W high %", "High cushion", "High ok"):
        if col not in out.columns:      # none of the holdings is ranked
            out[col] = np.nan
    order = {LEAVING: 0, SELL: 1, WATCH: 2, CLEAR: 3, UNKNOWN: 4}
    tight = out.apply(_tightness, axis=1, rules=rules)
    return (out.assign(_o=out["status"].map(order), _t=tight)
               .sort_values(["_o", "_t"]).drop(columns=["_o", "_t"]).reset_index(drop=True))


# The three rules are put on one scale to order the holds: a full rank buffer
# (40 places) counts as a 20% fall, the same scale the Actions page draws its
# rank bar on. PVRINOX, 24 places inside the buffer (= 12.0%), therefore sorts
# ahead of LAURUSLABS at a 12.6% EMA cushion (6 Nov), which read as out of
# order while the page said "clear of all three" for both (owner, 7 Nov).
RANK_SCALE = 0.20


def _rooms(row, rules: Rules) -> list[tuple[float, str, str]]:
    """(room on the common scale, rule, room as the reader sees it) per rule."""
    out = []
    room = row.get("Rank room")
    if room is not None and pd.notna(room):
        out.append((float(room) / rules.buffer_n * RANK_SCALE, "rank buffer",
                    f"{int(room)} places"))
    for col, rule in (("EMA cushion", "50D EMA"),
                      ("High cushion", f"−{(1 - rules.high_pct):.0%} line")):
        v = row.get(col)
        if v is not None and pd.notna(v):
            out.append((float(v), rule, f"{float(v) * 100:.1f}%"))
    return out


def nearest_rule(row, rules: Rules = Rules()) -> str:
    """The rule with the least room, and that room: "rank buffer · 24 places"."""
    rooms = _rooms(row, rules)
    if not rooms:
        return ""
    _, rule, room = min(rooms, key=lambda t: t[0])
    return f"{rule} · {room}"


def least_room(row, rules: Rules = Rules()) -> float | None:
    """The least room on any rule on the common scale (a fraction of price)."""
    rooms = _rooms(row, rules)
    return min(t[0] for t in rooms) if rooms else None


def _tightness(row, rules: Rules) -> float:
    """The smallest room left on any rule, on one scale, for sorting."""
    rooms = _rooms(row, rules)
    return min(t[0] for t in rooms) if rooms else 9.0


_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])")
_HOLDING = re.compile(r"([A-Za-z][A-Za-z0-9&./_-]{0,19})(?:\s*[@:]\s*[$]?\s*|\s+[$]?\s*)?"
                      r"((?<=[@:$\s])[0-9]+(?:\.[0-9]+)?)?(?=\s|$)\s*")


def read_holdings(text: str) -> tuple[list[tuple[str, float | None]], list[str]]:
    """(holdings, the parts that could not be read) of "NVDA 126.5, BRK.B@340, V".

    Entries are separated by commas, semicolons, new lines or only spaces; a
    price may carry thousands commas ("NVR 7,234.50"). A share class may be
    written BRK.B, BRK/B or BRK-B; the site's prices use Yahoo's hyphen, so the
    first two are rewritten to it. A stock written twice keeps its first entry.
    """
    out: list[tuple[str, float | None]] = []
    unread: list[str] = []
    seen = set()
    joined = _THOUSANDS.sub(lambda m: m.group().replace(",", ""), str(text or ""))
    for part in filter(None, (p.strip() for p in re.split(r"[,;\n]+", joined))):
        found, at = [], 0
        while at < len(part) and (m := _HOLDING.match(part, at)):
            found.append(m)
            at = m.end()
        if at < len(part):
            unread.append(part)
            continue
        for m in found:
            sym = re.sub(r"[./]", "-", m.group(1).upper())
            if sym not in seen:
                seen.add(sym)
                out.append((sym, float(m.group(2)) if m.group(2) else None))
    return out[:200], unread


def parse_holdings(text: str) -> list[tuple[str, float | None]]:
    return read_holdings(text)[0]
