"""Track Record: the frozen monthly history, month by month, against S&P 500.

Everything on this tab except the MTD cell is read from data/track_record.json
and is never recomputed here. That is the point of the tab: the Backtest tab
answers "what would this strategy have done", recomputed from live prices every
run; this one answers "what did it post", and that answer must not move because
a price got revised or a slider got nudged.
"""

from __future__ import annotations


import pandas as pd
import streamlit as st

from src.engine.extra_universe import SYSTEM_750, SYSTEM_NAMES, SYSTEMS
from src.engine.model_record import record_run
from src.engine.systems import inception, ledger_path, membership_for
from src.engine.track_record import (
    SHADOW_INCEPTION,
    SHADOW_LEDGER_PATH,
    SHADOW_NAME,
    load_ledger,
    summary_stats,
)
from src.ui import page_kit as kit
from src.ui import formats as _fmt
from src.ui.theme import render_saas_table


def _comparison_price_frame(system: str, selected_system: str, _fallback: pd.DataFrame) -> pd.DataFrame:
    """Build the MTD price frame from the system's own canonical universe.

    The Portfolio page normally loads the selected system's prices. That frame
    is valid for S&P 500, but it cannot be reused for Nano Cap because Nano
    is deliberately disjoint from the 750; Combined may contain both. The
    comparison must therefore resolve each system independently.

    Screener is the canonical current ranking-price source. Membership comes
    from the same point-in-time system timeline used by record_run(). No
    fallback to another system is allowed: doing so would silently report a
    wrong MTD portfolio under the right system name.
    """
    # For the system currently selected in Portfolio, use the exact same
    # validated price frame already consumed by record_run(). This keeps the
    # headline MTD and the side-by-side MTD numerically identical. Other systems
    # still resolve their own independent canonical price frame below.
    #
    # Returned directly, never through a cache: this branch used to sit inside
    # an st.cache_data keyed on the two system names only, so after the prices
    # moved on the comparison kept serving the frame it had pickled, for up to
    # an hour (and held a 28 MB copy of it).
    if system == selected_system:
        return _fallback
    try:
        from src.loaders import screener_cache

        store, revision = screener_cache.configured()
        if store is None:
            return pd.DataFrame()
        frame = _system_prices(system, revision, store)
    except Exception:
        # A missing canonical source is a data condition, not permission to
        # substitute the currently selected system's prices.
        return pd.DataFrame()
    return frame.copy(deep=False)


@st.cache_resource(show_spinner=False, ttl=3600, max_entries=4)
def _system_prices(system: str, store_revision: str, _store: pd.DataFrame) -> pd.DataFrame:
    """One system's closes from the shared Screener store, once per revision.

    The store is the app's own (src/loaders/screener_cache.py), not a second
    download; callers get a shallow copy, which pandas copy-on-write keeps
    from reaching this one.
    """
    history = membership_for(system)
    if not history:
        return pd.DataFrame()
    from src.loaders import price_source

    chosen = price_source.from_screener(_store)
    if chosen is None or chosen.close.empty:
        return pd.DataFrame()

    # Keep every symbol appearing in the system's membership timeline.
    # record_run() itself applies the point-in-time membership and former-
    # member logic, so the price frame should not be narrowed to the
    # currently selected Portfolio's symbols.
    symbols = set()
    baseline = history.get("baseline") or {}
    symbols.update(str(s).upper() for s in (baseline.get("symbols") or []))
    for change in history.get("changes") or []:
        symbols.update(str(s).upper() for s in (change.get("add") or []))
        symbols.update(str(s).upper() for s in (change.get("remove") or []))
    if not symbols:
        return pd.DataFrame()

    available = [c for c in chosen.close.columns
                 if str(c).upper() in symbols]
    return chosen.close.loc[:, available] if available else pd.DataFrame()


def _record_mtd(
    adj_close: pd.DataFrame, benchmark_close: pd.Series | None, system: str = SYSTEM_750
) -> dict:
    """Month-to-date under the RECORD's configuration, not the Backtest tab's.

    The Backtest tab's sliders are for exploring. If MTD were taken from
    whatever they happen to be set to, the running month would be measured on a
    different strategy from every frozen month beside it, and the year-to-date
    column would silently mix the two. So run the pinned configuration.
    """
    return record_run(adj_close, benchmark_close, system).get("live_meta", {}) or {}


def _pct(v: float | int | None) -> str:
    if v is None or pd.isna(v):
        return "—"
    try:
        return f"{_fmt.pct(float(v) * 100, fraction=False)}"
    except (TypeError, ValueError):
        return "—"


def grid_display(grid: pd.DataFrame) -> pd.DataFrame:
    if grid.empty:
        return grid
    out = grid.copy()
    for col in out.columns:
        if col == "YEAR":
            out[col] = out[col].astype(int).astype(str)
        elif col in ("SERIES", "SYSTEM"):
            continue
        else:
            out[col] = out[col].map(_pct)
    return out


def _tone(v: float | None) -> str:
    if v is None or pd.isna(v):
        return ""
    return "up" if v > 0 else "down" if v < 0 else ""


def _day(v) -> str:
    """A date as the rest of the site writes it (01 Oct 2026); a dash when absent."""
    try:
        return f"{pd.Timestamp(v):%-d %b %Y}" if v else "—"
    except (TypeError, ValueError):
        return str(v)


def month_cards_html(months: dict, mtd_period, mtd_val, mtd_bench) -> str:
    """One card per month: its return, the index's, and ahead or behind."""
    cards = []
    for key, e in sorted(months.items()):
        s, b = e.get("strategy"), e.get("benchmark")
        gap = "" if s is None or b is None else (
            f" · {'ahead' if s >= b else 'behind'} {abs(s - b) * 100:.1f} pts")
        tag = "recorded" if e.get("origin") == "recorded" else "backfilled"
        cards.append(
            f'<div class="mo {_tone(s)}"><span class="mo-h">{pd.Period(key, freq="M").strftime("%b %Y")}'
            f'<em>{tag}</em></span><span class="mo-v {_tone(s)}">{_pct(s).replace("-", "−")}</span>'
            f'<span class="mo-s">S&P 500 {_pct(b).replace("-", "−")}{gap}</span></div>'
        )
    if mtd_period is not None and mtd_val is not None:
        cards.append(
            f'<div class="mo live"><span class="mo-h" style="color:var(--c-ink)">{mtd_period.strftime("%b %Y")} · so far</span>'
            f'<span class="mo-v {_tone(mtd_val)}">{_pct(mtd_val).replace("-", "−")}</span>'
            f'<span class="mo-s">S&P 500 {_pct(mtd_bench).replace("-", "−")} · moves every session until the month closes</span></div>'
        )
    return f'<div class="mo-grid">{"".join(cards)}</div>'


def _render_rank_months(books: dict) -> None:
    """Show the selected monthly book using the app's shared table treatment."""
    if not books:
        with kit.card("Ranks by month", "tr_ranks", "needs the price history"):
            kit.empty("No monthly books to show yet.")
        return

    keys = sorted(books)
    month = st.selectbox(
        "Month",
        keys,
        index=len(keys) - 1,
        key="tr_rank_month",
        format_func=lambda k: pd.Period(k, freq="M").strftime("%B %Y"),
        label_visibility="collapsed",
    )
    df = books[month]
    a = df.attrs
    end_word = "latest session" if a.get("in_progress") else "month end"

    with kit.card(
        f"Ranks by month · {pd.Period(month, freq='M').strftime('%B %Y')}",
        "tr_ranks",
        f"{_day(a.get('start'))} → {_day(a.get('end'))} · {end_word}",
    ):
        show = df.copy()
        for col in ("Above 50D EMA start", "Above 50D EMA end", "In index end"):
            if col in show.columns:
                show[col] = show[col].map({True: "Yes", False: "No"}).fillna("—")

        # Keep the useful ranking fields first; the shared SaaS renderer gives
        # this table the same visual language as Calendar returns and the rest
        # of the Portfolio page.
        preferred = [
            "Symbol", "Rank at start", "Rank at end", "Weight %",
            "% of 52W high start", "% of 52W high end",
            "Above 50D EMA start", "Above 50D EMA end", "In index end",
        ]
        cols = [c for c in preferred if c in show.columns]
        rest = [c for c in show.columns if c not in cols]
        show = show[cols + rest]
        # These are places among the qualified (both filters passed), as Actions
        # quotes them; a stock that fails a filter has none and shows "—"
        # (audit, 8 Nov 2026: read as the overall rank beside Portfolio's).
        show = show.rename(columns={"Rank at start": "Qualified rank at start",
                                    "Rank at end": "Qualified rank at end"})
        render_saas_table(show, max_height=620)

        st.download_button(
            "Export CSV",
            df.to_csv(index=False).encode(),
            f"ranks_{month}.csv",
            "text/csv",
            key="dl_tr_ranks",
        )


def render_record_sections(
    adj_close: pd.DataFrame | None = None,
    benchmark_close: pd.Series | None = None,
    system: str = SYSTEM_750,
    show_reconstruction_note: bool = True,
) -> None:
    """The frozen record under the Portfolio's live book: since-inception figures,
    how much of it is evidence, each month, each month's ranks, provenance, and
    the three systems side by side. The equity curve and the calendar grid are
    the Portfolio's own cards, so they are not drawn twice."""
    live_meta = _record_mtd(adj_close, benchmark_close, system) if adj_close is not None else {}
    start = inception(system)
    try:
        ledger = load_ledger(ledger_path(system), start)
    except (ValueError, OSError) as exc:
        # A corrupt ledger is reported, never silently replaced with an empty
        # one -- that would present "no history" as a fact.
        st.error(f"Track record could not be read: {exc}")
        return

    months = ledger.get("months", {})
    lm = live_meta or {}
    mtd_val = lm.get("strategy_mtd")
    mtd_bench = lm.get("benchmark_mtd")
    mtd_period = pd.Period(lm["mtd_period"], freq="M") if lm.get("mtd_period") else None

    if not months:
        kit.empty("No months frozen yet.",
                  f"{SYSTEM_NAMES[system]}'s record starts with {start.strftime('%B %Y')}; "
                  "each month is frozen early the next month.")
        if mtd_val is not None and mtd_period is not None:
            st.html(month_cards_html({}, mtd_period, mtd_val, mtd_bench))
        render_comparison(adj_close, benchmark_close, system)
        return

    # The running month counts, everywhere: it is real money, and excluding it
    # from the headline while the grid compounds it gave two answers.
    stats = summary_stats(
        ledger,
        mtd={"period": mtd_period, "strategy": mtd_val, "benchmark": mtd_bench,
             "as_of": lm.get("as_of")} if mtd_period is not None else None,
    )
    if mtd_val is None and lm.get("rebalanced") and lm.get("fill_date") is not None:
        # The book is struck at the close of its fill session, so its first day of P&L is
        # the next one: the month has a portfolio but no return yet.
        _fill = pd.Timestamp(lm["fill_date"])
        kit.note(
            f"{_fill:%B %Y} has a new book but no return yet.",
            f"It was signalled on {pd.Timestamp(lm['signal_date']):%-d %b} and bought at the "
            f"{_fill:%-d %b} close ({lm.get('n_bought', 0)} bought, {lm.get('n_sold', 0)} sold, "
            f"{lm.get('n_held', 0)} held). Month-to-date starts accruing the next session. "
            "See Ranks by month for the book and its ranks.",
        )

    # Not Jensen's alpha: a simple difference, dividends reinvested on both sides.
    beat = stats["beat_rate"]
    n_beat = None if beat is None else round(beat * stats["months"])
    kit.readings([
        # The system's own start, not "YTD" (owner, 12 Oct 2026): Nano Cap and
        # Combined start in Oct 2026, and from Jan 2027 the 750's record is no
        # longer one calendar year.
        kit.Reading("Since inception", _pct(stats["total_return"]),
                    f"after costs · since {start.strftime('%b %Y')}",
                    _tone(stats["total_return"])),
        kit.Reading("S&P 500", _pct(stats["bench_return"]), "with dividends (SPY)", _tone(stats["bench_return"])),
        kit.Reading("Ahead of the index", _fmt.pts(stats["alpha"]),
                    (f"{n_beat} of {stats['months']} months beat it" if n_beat is not None else ""),
                    _tone(stats["alpha"])),
        kit.Reading("Worst month", _pct(stats["worst_month"]),
                    f"best {_pct(stats['best_month'])}", _tone(stats["worst_month"])),
    ], "Track record")

    # Owner, 2026-10-07: say it plainly. A record under a year is not annualised
    # at all (scaling 9 months up to a year is a guess, not a result); the
    # drawdown is the largest fall from a peak on month-end values.
    elapsed = float(stats.get("elapsed_months", 0) or 0) / 12.0
    parts = []
    if elapsed >= 1:
        parts.append(f"{_pct(stats['ann_return'])} a year over {elapsed:.1f} years")
    parts.append(f"{stats['positive_months']} of {stats['months']} months up")
    parts.append(f"largest fall from a peak {_pct(stats['max_drawdown'])} (month-end values)")
    basis = ledger.get("price_basis")
    _ = basis
    parts.append("Yahoo Finance closes with dividends reinvested, as in the benchmark "
                 "(SPY, the S&P 500 ETF)")
    kit.caption(" · ".join(parts) + ".")
    replayed = sorted(k for k, m in (ledger.get("months") or {}).items() if m.get("replayed"))
    if replayed:
        first, last = pd.Period(replayed[0], freq="M"), pd.Period(replayed[-1], freq="M")
        struck = (ledger["months"][replayed[-1]].get("struck_on") or "")
        as_it_stood = all(ledger["months"][k].get("universe") == "point_in_time" for k in replayed)
        kit.caption(f"{first.strftime('%b %Y')} to {last.strftime('%b %Y')} were replayed{f' on {struck}' if struck else ''}, "
                    + ("not recorded as they happened. Each was scored on the S&P 500 as it stood at that "
                       "month-end, but the rules were chosen with those months already known."
                       if as_it_stood else
                       "not recorded as they happened, and scored on today's S&P 500 list. Stocks added to "
                       "an index tend to be recent winners, so those months are likely flattered."))

    # How much of this record is EVIDENCE and how much is reconstruction.
    _backfilled = int(stats.get("backfilled", 0) or 0)
    _recorded = int(stats.get("recorded", 0) or 0)
    if _backfilled and show_reconstruction_note:
        _lead = (f"{_backfilled} of {_backfilled + _recorded} months are backfilled"
                 + (": the whole record is a reconstruction." if not _recorded else "."))
        kit.note(_lead, "Rebuilt later, not frozen as each month closed; only months marked "
                        "recorded were frozen as they closed."
                 + (" Each is scored on the index as it stood." if int(stats.get("current_universe", 0) or 0) == 0
                    else " They carry the backtest's survivorship bias."))
    if len(stats.get("configs", [])) > 1:
        kit.note("More than one strategy configuration.",
                 f"({', '.join(stats['configs'])}) Months under different settings are not one "
                 "continuous series.")

    _render_rank_months(
        (record_run(adj_close, benchmark_close, system).get("month_books") or {})
        if adj_close is not None else {}
    )

    render_comparison(adj_close, benchmark_close, system)
    render_shadow_books()


def comparison_frame(
    ledgers: dict[str, dict],
    live_meta: dict[str, dict] | None = None,
    shadow: dict | None = None,
) -> pd.DataFrame:
    """Calendar-style monthly returns for all three systems.

    A system is blank before its own inception. Its current-month cell uses
    that system's live MTD record, so the table never hides an active month
    merely because it has not been frozen yet.

    `shadow`, the Recommendation's ledger, adds a row of its frozen months
    only: it has no month to date, so the page runs no backtest for it.
    """
    live_meta = live_meta or {}
    frozen = {
        sys_id: ledgers.get(sys_id, {}).get("months", {})
        for sys_id in SYSTEMS
    }
    shadow_months = (shadow or {}).get("months", {})
    keys = sorted({k for months in [*frozen.values(), shadow_months] for k in months})
    current_periods = [
        pd.Period(meta["mtd_period"], freq="M")
        for meta in live_meta.values()
        if meta.get("mtd_period")
    ]
    if current_periods:
        keys.append(str(max(current_periods)))
    if not keys:
        return pd.DataFrame()

    periods = sorted(set(pd.Period(k, freq="M") for k in keys))
    periods = periods[-12:]

    rows = []
    for year in sorted({p.year for p in periods}, reverse=True):
        year_periods = [p for p in periods if p.year == year]
        for sys_id in SYSTEMS:
            # One system: its name is the index it picks from, so the book's
            # returns read as the S&P 500's.
            name = "Live book" if len(SYSTEMS) == 1 else SYSTEM_NAMES[sys_id]
            row = {"SYSTEM": name, "YEAR": str(year)}
            start = inception(sys_id)
            months = frozen[sys_id]
            live = live_meta.get(sys_id, {})
            live_period = (
                pd.Period(live["mtd_period"], freq="M")
                if live.get("mtd_period") else None
            )
            for p in year_periods:
                key = str(p)
                if p < start:
                    row[p.strftime("%b").upper()] = None
                    continue
                entry = months.get(key)
                if entry is not None:
                    row[p.strftime("%b").upper()] = entry.get("strategy")
                elif live_period is not None and p == live_period:
                    row[p.strftime("%b").upper()] = live.get("strategy_mtd")
                else:
                    row[p.strftime("%b").upper()] = None
            rows.append(row)
        if shadow is not None:
            row = {"SYSTEM": SHADOW_NAME, "YEAR": str(year)}
            for p in year_periods:
                entry = shadow_months.get(str(p)) if p >= SHADOW_INCEPTION else None
                row[p.strftime("%b").upper()] = entry.get("strategy") if entry else None
            rows.append(row)

    columns = ["SYSTEM", "YEAR"] + [p.strftime("%b").upper() for p in periods]
    return pd.DataFrame(rows)[columns]


def render_comparison(
    adj_close: pd.DataFrame | None = None,
    benchmark_close: pd.Series | None = None,
    selected_system: str = SYSTEM_750,
) -> None:
    """Three systems in the same calendar-return treatment as the Portfolio."""
    ledgers = {}
    live_meta = {}
    for sys_id in SYSTEMS:
        try:
            ledgers[sys_id] = load_ledger(ledger_path(sys_id), inception(sys_id))
        except (ValueError, OSError):
            ledgers[sys_id] = {}
        if adj_close is not None and not adj_close.empty:
            system_prices = _comparison_price_frame(sys_id, selected_system, adj_close)
            try:
                live_meta[sys_id] = _record_mtd(system_prices, benchmark_close, sys_id)
            except (ValueError, KeyError, TypeError, IndexError):
                # A secondary system must not take down the Portfolio page. Its
                # frozen ledger remains valid; only its live comparison point is
                # unavailable until that system's price history can be replayed.
                live_meta[sys_id] = {}

    try:
        shadow = load_ledger(SHADOW_LEDGER_PATH, SHADOW_INCEPTION)
    except (ValueError, OSError):
        shadow = {}
    table = comparison_frame(ledgers, live_meta, shadow)
    with kit.card(
        "The book and the recommendation",
        "tr_compare",
        "monthly returns · latest 12 months",
    ):
        if table.empty:
            kit.empty("Nothing recorded yet.")
        else:
            render_saas_table(grid_display(table))
            st.caption(f"{SHADOW_NAME}: 30 holdings · keep while in the top 90 · 200D EMA, "
                       f"on the S&P 500, from {SHADOW_INCEPTION.strftime('%b %Y')}; "
                       "not traded, frozen months only")



# ── Shadow books (owner, 11 Nov 2026: "I should be able to see all these
# shadows performance in site"). Recorded monthly by the track-record workflow,
# never traded; docs/MOMENTUM_PREREG.md has each one's test. ─────────────────

SHADOW_BOOKS = (
    ("data/shadow_s2.json", "shadow", "S2: volatility-scaled into SPY"),
    ("data/shadow_s1s2.json", "shadow", "S1 + S2: residual momentum, volatility-scaled"),
    ("data/shadow_f2.json", "f2_book", "F2: size-weighted book"),
)
SHADOW_LIVE_FROM = "2026-11"


def shadow_books_frame(root: str = ".") -> tuple[pd.DataFrame, dict]:
    """One row a month: the live book, each shadow and the S&P 500, as fractions;
    and each book's compounded total over the months shown."""
    import json
    import os

    cols: dict[str, dict[str, float]] = {}
    live, bench = {}, {}
    for path, field, name in SHADOW_BOOKS:
        full = os.path.join(root, path)
        if not os.path.exists(full):
            continue
        with open(full, encoding="utf-8") as fh:
            months = (json.load(fh).get("months") or {})
        cols[name] = {k: float(v[field]) for k, v in months.items() if v.get(field) is not None}
        for k, v in months.items():
            live.setdefault(k, float(v.get("live_book", v.get("strategy", float("nan")))))
            bench.setdefault(k, float(v.get("benchmark", float("nan"))))
    if not cols:
        return pd.DataFrame(), {}
    df = pd.DataFrame({"Live book": pd.Series(live), **{n: pd.Series(c) for n, c in cols.items()},
                       "S&P 500": pd.Series(bench)}).sort_index()
    totals = {c: float((1 + df[c].dropna()).prod() - 1) for c in df.columns}
    return df, totals


def render_shadow_books() -> None:
    df, totals = shadow_books_frame()
    with kit.card("Shadow books", "tr_shadows", "recorded beside the live book · not traded"):
        if df.empty:
            kit.empty("No shadow book recorded yet.")
            return
        show = df.copy()
        show.index = [pd.Period(k, freq='M').strftime('%b %Y') + (" (replayed)" if k < SHADOW_LIVE_FROM else "")
                      for k in show.index]
        show.loc["Total"] = pd.Series(totals)
        render_saas_table(show.map(_pct).rename_axis("Month").reset_index())
        st.caption(
            "Each shadow is a rule that showed promise in the pre-registered tests "
            "(docs/MOMENTUM_PREREG.md) but did not pass them, so it is recorded, not traded. "
            f"Months before {pd.Period(SHADOW_LIVE_FROM, freq='M').strftime('%b %Y')} are replays of a "
            "period the tests had already seen; only later months are evidence. S2 and "
            "S1 + S2 hold part of the money in SPY when momentum is volatile; F2 weights "
            "the same kind of book by each stock's traded value (up to 15% a name).")
