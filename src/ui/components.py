"""
Reusable UI Components and Widgets for the US Momentum Terminal.
Inspired by Investrack, Stockin.id, and Tickerboom financial terminal designs.
"""
from src.ui.tokens import C
from src.ui import page_kit as _kit

import html

from src.core.config import SITE_NAME
import re
from datetime import timedelta

import pandas as pd
import streamlit as st

from src.core.types import MarketRegime, RegimeData, SignalAlert
from src.ui.theme import is_tick_true



def count_above_ema(rank_df: pd.DataFrame, column: str = "Above 50 EMA") -> int:
    """Count stocks with `column` truthy, handling duplicate/unexpected columns."""
    ema_col = rank_df.get(column)
    if ema_col is None:
        return 0
    if isinstance(ema_col, pd.DataFrame):
        ema_col = ema_col.iloc[:, -1]
    if not isinstance(ema_col, pd.Series):
        ema_col = pd.Series(ema_col, index=rank_df.index)
    return int(to_bool_mask(ema_col).sum())


def to_bool_mask(values: "pd.Series | None") -> pd.Series:
    """Coerce a qualification column to a real boolean mask.

    "Above 50 EMA" and "Near 52W High" carry tick marks rather than booleans.
    Under pandas 3 they land in the string dtype, where summing CONCATENATES
    instead of counting, and an empty column sums to '' -- so
    ``int(col.sum())`` raised ``ValueError: invalid literal for int() with
    base 10: ''`` and took the Screener down in production. Using the column
    directly with ``&`` is unsafe for the same reason.

    Every other consumer already coerced these with .map(); this centralises
    that rule so the two representations cannot drift apart again.
    """
    if values is None:
        return pd.Series(dtype=bool)
    return pd.Series(
        [is_tick_true(v) for v in values],
        index=values.index,
        dtype=bool,
    )


BOOK_SIZE = 20   # the holdings the model book needs to fill


def passes_filters(rank_df: pd.DataFrame) -> pd.Series:
    """The stocks the strategy may hold: above the 50-day EMA, within 20% of the
    52-week high, and not held in place by an agreed takeover (filters.pinned_by_deal)."""
    ok = pd.Series(True, index=rank_df.index, dtype=bool)
    for col in ("Above 50 EMA", "Near 52W High"):
        if col in rank_df.columns:
            ok &= to_bool_mask(rank_df[col])
    if "Deal Pinned" in rank_df.columns:
        ok &= ~to_bool_mask(rank_df["Deal Pinned"])
    return ok


def compute_signals(rank_df: pd.DataFrame) -> list[SignalAlert]:
    """The Screener's signal chips: only what no other line on the page says.

    Regime and breadth are the market line's; the top-50 moves are the
    Screener's closing section (owner, 2026-09-27: no figure shown twice).
    """
    signals: list[SignalAlert] = []

    # Qualified count check (Safely parse boolean or string icons)
    rk_col = rank_df.get(
        "Composite Rank", rank_df.get("Rank", pd.Series(1, index=rank_df.index))
    )
    # Force native, index-aligned boolean masks. Pandas 3 / PyArrow-backed
    # columns can otherwise produce mixed-dtype logical operations at runtime.
    has_rank = pd.Series(rk_col.notna(), index=rank_df.index, dtype="bool")
    qualified = rank_df[passes_filters(rank_df) & has_rank]
    if len(qualified) < BOOK_SIZE:
        signals.append(
            SignalAlert(
                icon="⚠️",
                text="Fewer than 20 pass both filters",
                color=C.caution,
                category="risk",
            )
        )

    return signals



YEARLY_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                 "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def yearly_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per year: strategy, benchmark and alpha for the calendar year.

    Read straight from the grid's CY RETURN cells, so every number here is the
    one printed in that year's block below (owner, 9 Oct 2026). Nothing is
    recomputed. `months` counts the strategy's months with a return, so a year
    the window starts or ends inside reads as part of a year, not a whole one.
    """
    columns = ["YEAR", "STRATEGY", "BENCHMARK", "ALPHA", "MONTHS", "FIRST", "LAST"]
    if grid is None or grid.empty or "CY RETURN" not in grid.columns:
        return pd.DataFrame(columns=columns)
    rows = []
    for year, block in grid.groupby("YEAR", sort=True):
        by = {str(s).lower(): r for s, r in zip(block["SERIES"], block.to_dict("records"))}
        strat = by.get("strategy")
        alpha = by.get("alpha")
        bench = next((r for s, r in by.items() if s not in ("strategy", "alpha")), None)
        if strat is None:
            continue
        held = [m for m in YEARLY_MONTHS if m in strat and strat[m] is not None and pd.notna(strat[m])]
        rows.append({
            "YEAR": int(year),
            "STRATEGY": strat.get("CY RETURN"),
            "BENCHMARK": bench.get("CY RETURN") if bench is not None else None,
            "ALPHA": alpha.get("CY RETURN") if alpha is not None else None,
            "MONTHS": len(held),
            "FIRST": held[0] if held else None,
            "LAST": held[-1] if held else None,
        })
    return pd.DataFrame(rows, columns=columns)


def _render_yearly_summary(grid: pd.DataFrame, bench_name: str) -> None:
    """The year-by-year block above the monthly grids (presentation only).

    Laid out like the monthly blocks below it (owner, 9 Oct 2026): Strategy,
    the index and Alpha as rows, one column per year; a year the window only
    partly covers names its months under the year.
    """
    table = yearly_summary(grid)
    if table.empty:
        return

    def cell(value, points=False):
        if value is None or pd.isna(value):
            return '<td class="cr-empty">—</td>'
        number = float(value)
        tone = "positive" if number > 0 else "negative" if number < 0 else "flat"
        # Alpha is a difference of returns: points (owner, 8 Nov 2026, S97 d).
        shown = _kit.pts(number) if points else _kit.pct(number)
        return f'<td class="cr-value {tone}">{shown}</td>'

    heads = []
    for row in table.itertuples(index=False):
        span = ("" if row.MONTHS == 12 else
                f"{row.FIRST.title()}–{row.LAST.title()}" if row.MONTHS > 1 else
                (row.FIRST or "").title())
        sub = f'<span class="cr-part">{html.escape(span)}</span>' if span else ""
        heads.append(f"<th>{row.YEAR}{sub}</th>")
    series = [("Strategy", "strategy", "STRATEGY"), (bench_name, "benchmark", "BENCHMARK"),
              ("Alpha", "alpha", "ALPHA")]
    body = "".join(
        f'<tr><th scope="row" class="cr-series {klass}">{html.escape(label)}</th>'
        + "".join(cell(v, points=(col == "ALPHA")) for v in table[col]) + "</tr>"
        for label, klass, col in series
    )
    st.html(
        '<section class="cr-year cr-yearly"><div class="cr-year-head">'
        '<div><span class="cr-kicker">YEAR BY YEAR</span><h3>Calendar years</h3></div>'
        '<span class="cr-year-note">The CY column of each year below</span>'
        '</div><div class="cr-scroll"><table class="cr-table cr-yearly-table">'
        f'<thead><tr><th class="cr-series-head">Series</th>{"".join(heads)}</tr></thead>'
        f'<tbody>{body}</tbody></table></div></section>'
        '<style>.cr-yearly{margin-bottom:14px}'
        # .cr-table's own min-width (980px) comes later in the page, so this needs
        # the stronger selector: one year's figure sat 900px off a phone's screen.
        f'.cr-table.cr-yearly-table{{min-width:{120 + 74 * len(table)}px}}'
        '.cr-yearly-table .cr-part{display:block;font-weight:600;letter-spacing:0;'
        'text-transform:none;color:var(--c-faint);font-size: var(--fs-12);margin-top:2px}</style>'
    )


def _render_calendar_returns(grid: pd.DataFrame) -> None:
    """Render the calendar return grid as year-separated, responsive HTML tables.

    The underlying grid remains the engine's canonical compounded monthly/CY/FY
    data. This is presentation only: no returns are recalculated here.
    """
    if grid.empty:
        st.info("No full month in this window yet.")
        return

    month_cols = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                  "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    summary_cols = ["CY RETURN", "Q1", "Q2", "Q3", "Q4"]
    columns = month_cols + summary_cols

    def cell(value, *, summary=False, points=False):
        if value is None or pd.isna(value):
            return '<td class="cr-empty">—</td>'
        number = float(value)
        tone = "positive" if number > 0 else "negative" if number < 0 else "flat"
        extra = " cr-summary" if summary else ""
        # Alpha is a difference of returns: points, as the summary cards and the
        # yearly table show it (audit, 8 Nov 2026: this grid alone said "%").
        shown = _kit.pts(number) if points else _kit.pct(number)
        return f'<td class="cr-value {tone}{extra}">{shown}</td>'

    blocks = []
    for year, year_df in grid.groupby("YEAR", sort=True):
        rows = []
        for _, row in year_df.iterrows():
            series = str(row.get("SERIES", ""))
            series_class = (
                "strategy" if series.lower() == "strategy"
                else "alpha" if series.lower() == "alpha"
                else "benchmark"
            )
            cells = "".join(cell(row.get(col), summary=col in summary_cols,
                                 points=series_class == "alpha")
                            for col in columns)
            rows.append(
                f'<tr><th scope="row" class="cr-series {series_class}">'
                f'{html.escape(series)}</th>{cells}</tr>'
            )
        header = "".join(
            f'<th class="{"cr-summary-head" if col in summary_cols else ""}">{col}</th>'
            for col in columns
        )
        blocks.append(
            f'<section class="cr-year"><div class="cr-year-head">'
            f'<div><span class="cr-kicker">CALENDAR YEAR</span>'
            f'<h3>{int(year)}</h3></div>'
            f'<span class="cr-year-note">Monthly returns · compounded summaries</span>'
            f'</div><div class="cr-scroll"><table class="cr-table">'
            f'<thead><tr><th class="cr-series-head">Series</th>{header}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>'
        )

    # Ledger (audit F43): no box, shadow or gradient; the year under an ink
    # rule, 12px text at least, figures in tabular Sans, colour only for up
    # and down. One grid for Portfolio and Backtest.
    st.html("""
    <style>
      /* minmax(0, 1fr), not the default auto: an auto column grows to the
         980px table, so .cr-scroll had nothing to scroll and .cr-wrap cut the
         later months off (owner, on a phone, 25 Dec 2026). */
      .cr-wrap { display:grid; grid-template-columns:minmax(0,1fr); gap:22px; font-family:inherit; color:var(--c-ink); }
      .cr-year { background:transparent; border:0; border-top:1px solid var(--c-ink); border-radius:0; }
      .cr-year-head { display:flex; align-items:baseline; justify-content:space-between;
        gap:12px; padding:10px 0 6px; background:transparent; border:0; }
      .cr-kicker { display:none; }
      .cr-year-head h3 { margin:0; font-size: var(--fs-17); line-height:1.2; letter-spacing:0;
        color:var(--c-ink); font-weight:600; font-variant-numeric:tabular-nums; }
      .cr-year-note { color:var(--c-muted); font-size: var(--fs-12); text-align:right; }
      /* The scroller, and only the scroller, may be narrower than the table:
         without max-width the 980px table widened its parent and the whole
         page scrolled sideways on a phone (design audit, 8 Nov 2026). */
      .cr-wrap { max-width:100%; overflow-x:hidden; }
      .cr-scroll { overflow-x:auto; max-width:100%; -webkit-overflow-scrolling:touch; }
      .cr-table { border-collapse:collapse; width:100%;
        min-width:980px; font-size: var(--fs-13); font-variant-numeric:tabular-nums; }
      .cr-table th,.cr-table td { padding:8px 8px; text-align:right;
        border-bottom:1px solid var(--c-rule); white-space:nowrap; }
      /* 600, as every other table's header (design audit, 9 Nov 2026):
         this one alone was 500. */
      .cr-table thead th { background:transparent; color:var(--c-muted); font-size: var(--fs-12);
        font-weight:600; letter-spacing:0; border-bottom:1px solid var(--c-rule_strong); }
      .cr-table thead th:first-child { text-align:left; padding-left:0; }
      .cr-table tbody tr:last-child th,.cr-table tbody tr:last-child td { border-bottom:0; }
      .cr-series { text-align:left !important; padding-left:0 !important;
        font-size: var(--fs-13); font-weight:600; color:var(--c-ink); min-width:86px; border-left:0 !important; }
      /* The series name stays while the months scroll under it. */
      .cr-table th:first-child { position:sticky; left:0; z-index:1; background:var(--c-white) !important; }
      .cr-series.benchmark { color:var(--c-text_2); font-weight:500; }
      .cr-value { font-weight:500; }
      .cr-value.positive { color:var(--c-up); }
      .cr-value.negative { color:var(--c-down); }
      .cr-value.flat,.cr-empty { color:var(--c-faint); }
      .cr-summary-head { background:var(--c-subtle) !important; color:var(--c-ink) !important; font-weight:600 !important; }
      .cr-summary { background:var(--c-subtle); font-weight:600; }
      .cr-table td.cr-summary { border-left:1px solid var(--c-rule); }
      @media(max-width:640px) {
        .cr-year-note { max-width:150px; font-size: var(--fs-12); }
        .cr-table { min-width:940px; }
        .cr-table th,.cr-table td { padding:8px 7px; }
      }
    </style>
    """)
    st.html('<div class="cr-wrap">' + "".join(blocks) + '</div>')

def _status_pill_html() -> str:
    """Green "Prices · closes of 25 Sep", or amber naming the stale source."""
    try:
        items = data_freshness()
    except Exception:
        items = []
    stale = [i for i in items if i.get("stale")]
    prices = next((i for i in items if i.get("label") == "Prices"), None)
    if stale:
        lead, tail = f"{stale[0]['label']} · ", str(stale[0]["as_of"])
        cls = "hdr-pill hdr-pill-warn"
    elif prices is not None:
        lead, tail = "Prices · closes of ", str(prices["as_of"])
        cls = "hdr-pill"
    else:
        return ""
    # The lead words drop on a phone; the date and the colour carry it there.
    return (f'<span class="{cls}" title="{html.escape(lead + tail)}"><span class="hdr-dot"></span>'
            f'<span><span class="hdr-pill-lead">{html.escape(lead)}</span>{html.escape(tail)}</span></span>')


_MENU_GROUPS = (
    ("My book", ("Dashboard", "Portfolio", "Actions", "Watchlist")),
    ("Market", ("Screener", "Sectors", "RRG", "Market Breadth")),
    ("Method", ("Backtest", "Configuration", "Guide")),
)
_QUICK_PAGES = ("Dashboard", "Actions", "Screener", "Portfolio")


# The header says what it measures (owner, 8 Nov 2026): "S&P 500 2.9% above its
# 200D EMA". "Trend: up" sat above the Dashboard's "No clear trend" (four
# measures) and read as a contradiction (audit U-H1); "Bullish" before it read
# as a market call.


def render_header_kpi_bar(
    regime: RegimeData,
    total_stocks: int,
    above_ema: int,
    pct_above_ema: float,
    near_high: int | None = None,
    nav_pages: list | None = None,
    active_page: object | None = None,
) -> None:
    """Top bar (brand, page links, data status, and responsive menu) and market line.

    Desktop exposes every primary page directly; the compact menu is reserved
    for narrower viewports where the full navigation no longer fits.
    """
    bullish = regime.status == MarketRegime.BULLISH
    regime_cls = "mkt-up" if bullish else "mkt-down"
    dist = regime.distance_pct
    # An unknown regime must read as unknown. With no usable benchmark the
    # loader returns UNKNOWN with distance 0.0 and price 0.0, and the header
    # printed "S&P 500 0.0% above its 200D EMA" beside a level of "0" --
    # a wrong number stated as fact, which is worse than an error page
    # (launch slot 5, 10 Nov 2026).
    unknown = regime.status == MarketRegime.UNKNOWN or not regime.current_price
    if unknown:
        regime_cls = "mkt-flat"
        dist_text = "— no reading"
        level_text = "—"
    else:
        dist_text = f"{abs(dist):.1f}% {'above' if dist >= 0 else 'below'}"
        level_text = f"{regime.current_price:,.0f}"
    market_html = f"""
    <div role="status" aria-label="Market status dashboard" class="mkt-snapshot">
        <div class="mkt-item mkt-regime-item">
            <span class="{regime_cls} mkt-regime"><span class="mkt-dot" aria-hidden="true">●</span>S&P 500 {html.escape(dist_text)}{"" if unknown else " its 200D EMA"}</span>
        </div>
        <div class="mkt-item mkt-index">
            <span class="mkt-label" title="The S&P 500 fund's price; the index itself is about ten times higher">SPY</span>
            <strong>{level_text}</strong>
        </div>
        <div class="mkt-item">
            <span class="mkt-label">Universe</span>
            <strong>{total_stocks}</strong>
        </div>
        <div class="mkt-item">
            <span class="mkt-label">Above 50D EMA</span>
            <strong>{above_ema} <em>({pct_above_ema:.0f}%)</em></strong>
        </div>
        {"" if near_high is None else f'<div class="mkt-item"><span class="mkt-label" title="Within 20% of the 52-week high">Near 52W high</span><strong>{near_high} <em>({near_high / total_stocks * 100 if total_stocks else 0:.0f}%)</em></strong></div>'}
    </div>
    """

    # One menu key per page. Streamlit keeps a keyed popover open across the
    # rerun its own contents trigger, and choosing a page IS such a rerun: on
    # desktop the menu stayed open over the page just chosen until the reader
    # clicked elsewhere (production QA run 570's screenshot, which is also
    # why that run could not click "Reset to defaults"). A key that changes
    # with the page makes the next page's menu a new, closed popover.
    _page_slug = re.sub(
        r"[^A-Za-z0-9_-]", "_", str(getattr(active_page, "url_path", "") or "home"))
    with st.container(key="app_header_shell", width="stretch", horizontal=True,
                      vertical_alignment="center", gap="small", wrap=False):
        # The brand is the way home: a page link to the Dashboard, so it opens
        # in place like every other page link (and clears ?stock=). Named
        # exactly as the site is, as the owner asked.
        if nav_pages:
            with st.container(key="app_brand", width="content"):
                st.page_link(nav_pages[0], label=SITE_NAME)
        else:
            st.html(f'<span class="hdr-title">{html.escape(SITE_NAME)}</span>', width="content")
        if nav_pages:
            # Owner, 7 Nov 2026 (audit decision 6): on a desktop the four pages
            # read most often sit beside the menu; the menu keeps all eleven.
            # CSS hides this row below 1024 px, where the menu alone shows.
            with st.container(key="app_quicklinks", horizontal=True,
                              vertical_alignment="center", gap=None, width="content"):
                for _title in _QUICK_PAGES:
                    _p = next((x for x in nav_pages if getattr(x, "title", "") == _title), None)
                    if _p is None:
                        continue
                    _state = "navon" if _p is active_page else "navoff"
                    with st.container(key=f"{_state}_quick_{_title.lower()}", width="content"):
                        st.page_link(_p)
        pill = _status_pill_html()
        if pill:
            st.html(pill, width="content")
        if nav_pages:
            # The only navigation, on every screen (owner, 7 Nov: "a hamburger
            # menu only", the menu's old style). The desktop link row is gone.
            # ":material/menu:" draws the same three bars and is announced as
            # "menu"; the "☰" glyph was read as "trigram for heaven" (audit F23).
            with st.popover(
                    ":material/menu:",
                    type="tertiary",
                    help="Open navigation",
                    width=320,
                    key=f"app_nav_menu_{_page_slug}",
                ):
                    # Regrouped by what the reader is doing (owner, 7 Nov, audit
                    # decision): their book, the market, and how it works. Pages
                    # are picked by title, so a reordered page list cannot
                    # move a page into the wrong group.
                    _by_title = {getattr(x, "title", ""): x for x in nav_pages}
                    _placed = set()
                    for _group, _titles in _MENU_GROUPS:
                        _pages = [_by_title[t] for t in _titles if t in _by_title]
                        if not _pages:
                            continue
                        st.markdown(f"**{_group}**")
                        for _p in _pages:
                            _placed.add(id(_p))
                            _state = "navon" if _p is active_page else "navoff"
                            with st.container(key=f"{_state}_{_group.lower().replace(' ', '_')}_{getattr(_p, 'url_path', '') or 'home'}",
                                              width="stretch"):
                                st.page_link(_p)
                    _rest = [x for x in nav_pages if id(x) not in _placed]
                    for _p in _rest:  # a page added later still shows
                        _state = "navon" if _p is active_page else "navoff"
                        with st.container(key=f"{_state}_more_{getattr(_p, 'url_path', '') or 'home'}", width="stretch"):
                            st.page_link(_p)
    # Every page draws this header, so a failed background update shows on all
    # of them, phone included (the pill above shrinks to a date there).
    notice = stale_prices_notice()
    if notice:
        st.html(f'<div class="stale-notice" role="alert">{html.escape(notice)}</div>')
    pending = pending_history_notice()
    if pending:
        st.html(f'<div class="stale-notice stale-notice-info" role="status">{html.escape(pending)}</div>')
    # The skip link's target sits in the same element, so it adds no block.
    st.html(market_html + '<span id="content" class="skip-target" tabindex="-1"></span>')


def signal_chips_html(signals: list[SignalAlert]) -> str:
    """The Screener's signal chips, for its title row ("" when there are none)."""
    chips = "".join(
        f'<span class="sig-chip" style="color:{s.color};background:{s.color}14;'
        f'border-color:{s.color}2E;font-size:0.9rem">{html.escape(str(s.text))}</span>'
        for s in signals
    )
    return (f'<div class="sig-row" role="status" aria-label="Signals today">{chips}</div>'
            if chips else "")


# Sources whose age is worth stating, and how many trading days each may fall
# behind before it is called stale. Market caps publish only after
# the close, so being one trading day behind is their normal state, not a fault.
# (date fact, label, tolerance in trading days, "source is loaded" fact)
#
# The fourth entry matters. A source whose date is unknown used to be dropped
# from the ribbon entirely, so "Market caps" simply vanished when the committed
# snapshot predated AsOf stamping -- the reader saw a clean bar and had no way
# to tell a source was being used undated. If the loader says it loaded
# something, it gets a chip, dated or not.
_FRESHNESS_SOURCES: list[tuple[str, str, int, str | None]] = [
    ("price_as_of", "Prices", 1, "price_path"),
    ("mcap_as_of", "Market caps", 1, "mcap_path"),
    ("ath_as_of", "All-time highs", 3, "ath_path"),
]


def data_freshness() -> list[dict]:
    """Age of each data source, judged in trading days.

    Read from the startup telemetry the loaders already record, so the twelve
    views that render the footer need no extra arguments and cannot disagree
    with each other about how old the data is.

    Trading days, not calendar days: a Monday showing Friday's market caps is
    current, and a festival cluster must not read as an outage.
    """
    from datetime import date as _date

    from src.core import startup_metrics as _metrics
    from src.core.market_time import ny_today, trading_days_behind

    facts = _metrics.snapshot().get("facts", {})
    items: list[dict] = []
    for key, label, tolerance, presence_key in _FRESHNESS_SOURCES:
        raw = facts.get(key)
        if not raw:
            # No date. If the loader reported using this source anyway, say so
            # rather than omitting the row -- an undated snapshot could be any
            # age, which is the definition of stale.
            presence = str(facts.get(presence_key) or "").strip() if presence_key else ""
            if key == "ath_as_of" and presence in {"absent", "unreadable", "malformed"}:
                # The snapshot is missing, so the engine fell back to the high
                # water mark of the two-year window. That is NOT an all-time
                # high, and the column should not be read as one.
                items.append({
                    "label": label,
                    "as_of": "2y window, not all-time",
                    "date": None,
                    "behind": None,
                    "stale": True,
                    "source": presence,
                })
            elif presence and presence not in {"absent", "unreadable", "malformed"}:
                items.append({
                    "label": label,
                    "as_of": "date unknown",
                    "date": None,
                    "behind": None,
                    "stale": True,
                    "source": presence,
                })
            continue
        try:
            as_of = _date.fromisoformat(str(raw)[:10])
        except ValueError:
            continue
        behind = trading_days_behind(as_of)
        # None means older than the horizon entirely, which is stale by any
        # reading. Anything within tolerance is simply the publication lag.
        stale = behind is None or behind > tolerance
        items.append({
            "label": label,
            "as_of": as_of.strftime("%-d %b"),
            # The date itself, for callers that need a different format or the
            # year. Re-parsing "28 Aug" to get it back is how a second, subtly
            # different notion of the as-of date gets born.
            "date": as_of,
            "behind": behind,
            # behind == 0 means "the most recent TRADING day", which on a
            # weekend or a holiday is not today. The ribbon needs to tell those
            # apart: printing "21 Aug - today" on a Sunday reads as a bug in
            # the pipeline, and a freshness indicator that raises a false alarm
            # is failing at the one job it has.
            "is_today": as_of == ny_today(),
            "stale": stale,
            "source": facts.get(presence_key) if presence_key else None,
        })

    # Coverage on the priced row, and the session held back behind it.
    #
    # The ranking stops at the newest session the vendor has finished, so the
    # frame can visibly reach a later date than the table is labelled with. On
    # 2026-09-18 that was 17 Sep in the frame against 16 Sep on the table, and
    # with only the date shown it reads as the pipeline being a day stale --
    # or, worse, as the table silently describing 17 Sep. Naming both, with
    # the coverage that decided it, is the difference between a deliberate
    # wait and an apparent fault.
    prices = next((i for i in items if i["label"] == "Prices"), None)
    if prices is not None:
        prices["coverage"] = str(facts.get("price_coverage") or "").strip() or None

    # WHICH source produced the ranking, and on what the 52-week high is
    # measured. Not a detail: on screener data the high is taken from CLOSES
    # because no intraday high exists in that feed, which moves the
    # "within 5% of the 52-week high" gate from 22 names to 50 on the live
    # universe. A reader comparing this screener against a chart elsewhere has
    # to be able to see why the two disagree.
    source = str(facts.get("price_source") or "").strip()
    if source:
        # Which history produced the table, under its display name. The reader
        # needs this to make sense of the 52-week-high chip below and of the
        # ATR columns being present or absent -- those follow from the source,
        # and without it they look arbitrary.
        from src.loaders.price_source import display_name

        items.append({
            "label": "Ranked from",
            "as_of": display_name(source),
            "date": None,
            "behind": 0,
            "is_today": False,
            "stale": False,
            "phrase": "",
            "source": source,
        })
    if source and prices is not None:
        prices["source"] = source
        basis = str(facts.get("price_high_basis") or "").strip()
        if basis:
            prices["high_basis"] = basis

    deferred_day = str(facts.get("price_deferred_as_of") or "").strip()
    if deferred_day:
        try:
            _d = _date.fromisoformat(deferred_day[:10])
        except ValueError:
            _d = None
        if _d is not None:
            cov = str(facts.get("price_deferred_coverage") or "").strip()
            items.append({
                "label": "Latest session",
                "as_of": _d.strftime("%-d %b"),
                "date": _d,
                "behind": 0,
                "is_today": _d == ny_today(),
                # Not a fault and must not render as one. The vendor may publish
                # a session in parts; waiting for the rest is the correct behaviour, and an amber chip here would
                # train the reader to ignore the ones that do mean something.
                "stale": False,
                "coverage": cov or None,
                "phrase": " · still publishing",
                "source": "deferred",
            })

    # Prices are judged against the session they should hold by now, not by a
    # flat one-day allowance: on Saturday 10 Oct the 9 Oct sync had failed and
    # 8 Oct read as current all day. A session held back while Screener is
    # still publishing it is waiting, not missing.
    if prices is not None and prices.get("date") is not None:
        from src.core.market_time import last_due_session

        due = last_due_session()
        held = next((i["date"] for i in items if i.get("source") == "deferred"), None)
        if due is not None:
            missing = prices["date"] < due and not (held is not None and held >= due)
            prices["stale"] = missing
            prices["due"] = due if missing else None
    return items


def pending_history_notice(path=None) -> str:
    """One line naming the index members Screener has no history for yet ("" when none).

    Written by the nightly Screener sync (``data/screener_pending_history.json``),
    which also fails its run while the list is non-empty.
    """
    import json
    from datetime import date as _date
    from pathlib import Path

    target = Path(path) if path else Path(__file__).resolve().parents[2] / "data" / "screener_pending_history.json"
    try:
        pending = json.loads(target.read_text(encoding="utf-8")).get("symbols") or {}
    except (OSError, ValueError, AttributeError):
        return ""
    if not pending:
        return ""
    parts = []
    for sym, since in sorted(pending.items()):
        try:
            parts.append(f"{sym} (since {_date.fromisoformat(str(since)).strftime('%-d %b')})")
        except ValueError:
            parts.append(str(sym))
    return "No price history for new index member" + ("s " if len(parts) > 1 else " ") + ", ".join(parts)


def stale_prices_notice() -> str:
    """One line naming the session the prices lack, or "" when they are current."""
    try:
        prices = next((i for i in data_freshness() if i.get("label") == "Prices"), None)
    except Exception:
        return ""
    if not prices or not prices.get("stale") or prices.get("date") is None:
        return ""
    have = prices["date"].strftime("%-d %b")
    due = prices.get("due")
    if due is None:
        return f"Prices stop at {have} and are behind. A background price update has failed or is late."
    return (f"Prices stop at {have}; {due.strftime('%-d %b')}'s closes were due by "
            f"{(due + timedelta(days=1)).strftime('%-d %b')}, 09:00 ET. "
            "The nightly price update has failed or is late, so rankings use the older prices.")


def age_phrase(item: dict) -> str:
    """How old a source is, in words. The one place that decides.

    Used by the freshness ribbon at the foot of the page and by the date in the
    header, which must agree: they are two renderings of one fact, and when
    they disagreed the header was the one people believed.
    """
    from src.core.market_time import session_is_complete

    # An item may state its own age in words. "Latest session" is the case:
    # it is not behind anything, it is ahead and still arriving, and every
    # phrase below would misdescribe that.
    # `is not None`, not truthiness: an item may deliberately want NO phrase.
    # "Ranked from: screener" needs no age suffix, and an empty string that
    # fell through to the age logic read as "Ranked from: screener - latest
    # session", which describes nothing.
    override = item.get("phrase")
    if override is not None:
        return str(override)

    behind = item.get("behind")
    if behind is None:
        return " · stale"
    if behind <= 0:
        if not item.get("is_today"):
            return " · latest session"
        # Today's row exists from the first trade of the day. Until the session
        # settles it is a running quote, not a close, and saying plainly
        # "today" invites the reader to treat a 09:20 print as the day's
        # result.
        day = item.get("date")
        if day is not None and not session_is_complete(day):
            return " · today, session open"
        return " · today"
    if behind == 1:
        return " · 1 trading day behind"
    return f" · {behind} trading days behind"


def render_freshness_ribbon() -> None:
    """A bottom ribbon mirroring the signal ribbon at the top of the page.

    Same chip language as render_signal_alerts, deliberately: the top strip
    tells you what the market did, this one tells you how current the numbers
    behind it are, and a reader should not have to learn two visual idioms to
    read the same page.

    Every source is shown with its as-of date, not just the stale ones. A
    warning that appears only on failure means the normal state tells the
    reader nothing; a date that is always present makes staleness self-evident
    and earns trust the rest of the time. Stale sources turn amber and lead.
    """
    items = data_freshness()
    if not items:
        return

    # Stale first: the thing a reader needs to notice should not be third.
    items = sorted(items, key=lambda i: (not i["stale"],))

    # One quiet line, not pills (audit F48, F46): "Prices: 6 Nov · 752/752 ·
    # latest session · Market caps: …". A stale source leads, in amber; no
    # emoji.
    parts = []
    for item in items:
        age = age_phrase(item)
        label = html.escape(str(item["label"]))
        as_of = html.escape(str(item["as_of"]))
        cov = str(item.get("coverage") or "").strip()
        if cov:
            as_of = f"{as_of} · {html.escape(cov)}"
        # Amber for a stale source, Ledger blue for a current one (owner, 7 Nov).
        color = C.caution if item["stale"] else C.up
        weight = 600 if item["stale"] else 500
        parts.append(f'<span style="color: {color}; font-weight: {weight};">{label}: {as_of}{age}</span>')

    sep = '<span aria-hidden="true" style="color: var(--c-faint);">·</span>'
    st.markdown(
        '<div role="status" aria-label="Data freshness" style="display: flex; flex-wrap: wrap; '
        "align-items: baseline; gap: 4px 10px; padding: 14px 0 4px; border-top: 1px solid var(--c-rule); "
        'margin-top: 22px; margin-bottom: 2px; font-family: var(--font-ui); font-size: var(--fs-12);">'
        f"{sep.join(parts)}</div>",
        unsafe_allow_html=True,
    )


def gap_count(rank_df: pd.DataFrame) -> int:
    """Stocks flagged 🔴 (gap-filled >10%) in the Data Gap column.

    Contains, not equals: the cell can carry more than one mark -- a stock
    ranked on its last print appends CARRIED_MARK -- and eleven views used to
    count with ``== "🔴"``, which silently dropped exactly those rows.
    """
    col = rank_df.get("Data Gap") if rank_df is not None else None
    if col is None:
        return 0
    return int(col.astype(str).str.contains("🔴", regex=False).sum())


def page_footer(rank_df: pd.DataFrame) -> None:
    """The footer for a page over the ranking. Call it on every way out of a
    page, an early return included, or that state ends without one."""
    render_data_quality_footer(
        total_stocks=len(rank_df),
        gap_count=gap_count(rank_df),
        short_count=int((rank_df.get("Short History", pd.Series()) == "Yes").sum()),
    )


def render_data_quality_footer(
    total_stocks: int, gap_count: int, short_count: int, *, details: bool = False
) -> None:
    """Renders the data quality footer bar, including how old each source is.

    The signature is unchanged on purpose: twelve views call this, and the
    freshness figures come from the loaders' own telemetry rather than from
    twelve call sites that could drift apart.

    The as-of date is shown ALWAYS, not only when something is wrong. A
    warning that appears only on failure means the normal state tells the
    reader nothing; a date that is always present makes staleness
    self-evident and earns trust the rest of the time.

    Styling is inline to match the rest of this bar. The design-system
    stylesheet was reverted, so class-based styling would render unstyled.
    """
    # Drawn here rather than at twelve call sites, for the same reason the
    # freshness figures are read from telemetry: one place to change, and no
    # way for two tabs to disagree.
    #
    # The ribbon owns the as-of dates. This bar used to restate all of them one
    # line below it, plus a "some data is behind" flag duplicating the amber
    # chips -- the same three dates printed twice, a few pixels apart, in two
    # different visual idioms. The ribbon is the better of the two (it carries
    # the age, colours staleness, and leads with the stale source), so the bar
    # keeps only what is unique to it: coverage, data-quality counts, and the
    # stop-loss convention.
    # Only the Screener shows the data line (owner, 8 Nov 2026: "only show this on
    # Screener page, rest pages don't need it"). Every other page keeps the
    # copyright; the header's price chip still carries the closes' date.
    if not details:
        st.html('<div style="display: flex; padding: 6px 0 24px; font-family: var(--font-ui); font-size: var(--fs-12);">'
                f'<span style="margin-left: auto; color: var(--c-text_2);">© {html.escape(SITE_NAME)}</span></div>')
        return
    render_freshness_ribbon()

    # One source here: Yahoo's daily bars, committed to the repository nightly.
    _public_where = "Yahoo Finance"
    source_note = (
        f'<span style="color: var(--c-faint);">·</span><span>Data from: '
        f'<strong style="color: var(--c-ink);">{html.escape(_public_where)}</strong></span>'
        if _public_where else ""
    )
    footer_html = f"""
    <div style="display: flex; align-items: center; gap: 8px 12px; flex-wrap: wrap; padding: 6px 0 24px; font-family: var(--font-ui); font-size: var(--fs-12); color: var(--c-muted);">
        <span>Gap-filled over 10% (12 months): <strong style="color: {"var(--c-caution)" if gap_count else "var(--c-ink)"};">{gap_count}</strong></span>
        <span style="color: var(--c-faint);">·</span>
        <span>Short history (under 126 sessions): <strong style="color: var(--c-ink);">{short_count}</strong></span>
        {source_note}
        <span style="margin-left: auto; color: var(--c-text_2);">© {html.escape(SITE_NAME)}</span>
    </div>
    """
    st.html(footer_html)
