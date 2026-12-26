"""The home page: is anything in the book at risk, and what happens next.

Owner, 7 Nov 2026: a dashboard as the home page, drawn in "Paper B · Ledger",
with tipsheet's ideas taken from their original sources. Every figure here
comes from something another page already computes, from the same function:
the model book and its month from the Track Record replay (as Portfolio), the
rules and the rebalance plan from Actions, the industry board from Sectors.
The one new input is NSE's index levels (src/loaders/index_levels.py), shown
only when their S&P 500 matches NSE's own daily closes.

The market line (regime, breadth) is in the header on every page, so it is
not repeated here.
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from src.core.market_time import ny_now
from src.engine import size_leadership as sl
from src.engine.actions import plan_rebalance
from src.engine.exit_watch import (
    LEAVING,
    SELL,
    STATUS_LABEL,
    UNKNOWN,
    WATCH,
    RANK_SCALE,
    Rules,
    assess,
    least_room,
    nearest_rule,
)
from src.engine.systems import membership_for
from src.engine.track_record import TRACK_RECORD_CONFIG
from src.loaders.index_levels import fetch_index_levels, fetch_total_levels, nse_benchmarks
from src.ui import formats as fmt
from src.ui import page_kit as kit
from src.ui.page_kit import _series_of
from src.ui.canonical_book import current_book
from src.ui.components import gap_count, render_data_quality_footer
from src.ui.system_param import page_href, stock_href
from src.ui.page_kit import page_nav_html
from src.ui.views.actions_view import _day, _sessions_between, next_rebalance, signal_is_final
from src.ui.views.market_questions_view import market_strip_html, render_market_questions, size_closes

AT_RISK_ROWS = 8


def _pct(v, signed: bool = True) -> str:
    if v is None or pd.isna(v):
        return "—"
    v = round(float(v) * 100, 1)
    sign = ("+" if v > 0 else "−" if v < 0 else "") if signed else ("−" if v < 0 else "")
    return f"{sign}{abs(v):.1f}%"


def _tone(v) -> str:
    return "" if v is None or pd.isna(v) or round(float(v), 4) == 0 else ("up" if v > 0 else "down")


def _link(sym: str) -> str:
    return f'<a href="{stock_href(sym)}" target="_self">{html.escape(sym)}</a>'


def headline_parts(mtd, bench_mtd, n_watch: int, n_sell: int, check: pd.Timestamp,
                   leaving: list[str] | None = None, fill: pd.Timestamp | None = None) -> tuple[str, str]:
    """The page's news, as tipsheet opens a page: the month's result as the
    title, the risk and the next date beneath it. ``fill``: the trades' day, once the
    month has closed and the list is final."""
    def moved(v) -> str:
        r = round(float(v) * 100, 1)
        return f"rose {abs(r):.1f}%" if r > 0 else f"fell {abs(r):.1f}%" if r < 0 else "was flat"
    span = "this month" if fill is None else f"in {check:%B}"
    if mtd is not None and pd.notna(mtd):
        title = f"The book {moved(mtd)} {span}"
        if bench_mtd is not None and pd.notna(bench_mtd):
            title += f"; the S&P 500 {moved(bench_mtd)}"
    else:
        title = f"The book {span}"
    risk = []
    if n_sell:
        risk.append(f"{n_sell} holding{'s' if n_sell != 1 else ''} "
                    + ("would be sold if the month ended today" if fill is None else "to sell"))
    if leaving:
        risk.append(f"{', '.join(leaving)} {'is' if len(leaving) == 1 else 'are'} leaving without a sale")
    if n_watch and fill is None:
        risk.append(f"{n_watch} {'is' if n_watch == 1 else 'are'} close to a rule")
    if fill is not None:
        return title, ("; ".join(risk) if risk else "Nothing to sell") + \
            f"; the trades fill at the close of {_day(fill, weekday=True)}, ranked on the {_day(check)} close."
    sub = ("; ".join(risk) if risk else "No holding is close to a rule") + \
        f"; the next rebalance is {_day(check, weekday=True)}."
    return title, sub


def _at_risk_html(a: pd.DataFrame, rules: Rules) -> str:
    rows = a[a["status"] != UNKNOWN].copy()
    rows["_room"] = [least_room(r, rules) for _, r in rows.iterrows()]
    # No room to measure when a stock left the index or stopped trading; it is
    # still going, so it comes before the holds, not after them.
    going = rows["status"].isin([SELL, LEAVING]) & rows["_room"].isna()
    rows = (rows.assign(_room=rows["_room"].astype(float).mask(going, -1.0))
            .sort_values("_room", na_position="last").head(AT_RISK_ROWS))
    out = []
    for _, r in rows.iterrows():
        room = r["_room"]
        w = 0.0 if room is None or pd.isna(room) else max(2.0, min(100.0, room / RANK_SCALE * 100))
        status = r["status"]
        rule = r["why"] if status in (SELL, LEAVING) else nearest_rule(r, rules)
        out.append(
            f'<div class="db-risk-row {status}" role="row"><span class="db-sym" role="rowheader">{_link(str(r["Symbol"]))}'
            f'<small>{html.escape(str(r.get("Industry") or ""))}</small></span>'
            f'<span class="db-status" role="cell">{html.escape(STATUS_LABEL[status])}</span>'
            f'<span class="db-rule" role="cell">{html.escape(rule)}</span>'
            f'<span class="db-bar" aria-hidden="true"><i style="width:{w:.0f}%"></i></span></div>')
    head = ('<div class="db-risk-row db-head" role="row"><span role="columnheader">Holding</span>'
            '<span role="columnheader">At rebalance</span>'
            '<span role="columnheader">Nearest rule · room</span><span aria-hidden="true">Room</span></div>')
    return f'<div class="db-risk" role="table" aria-label="Book at risk">{head}{"".join(out)}</div>'


def _names(symbols) -> str:
    return ", ".join(_link(s) for s in symbols) if symbols else "none"


def _size_html(res: sl.SizeLeadership) -> str:
    cols = [w for w in sl.WINDOWS if w in res.starts]
    head = "".join(f"<th>{w}M<small>from {res.starts[w]:%-d %b}</small></th>" for w in cols)
    body = []
    for name in [n for _, n in sl.INDICES] + ["S&P 1500"]:
        r = res.table.loc[name]
        cells = []
        for w in cols:
            if name == "S&P 1500":
                cells.append(f'<td class="{_tone(r[f"{w}M"])}">{_pct(r[f"{w}M"])}</td>')
            else:
                rel, ab = r[f"{w}M vs 500"], r[f"{w}M"]
                cells.append(f'<td><b class="{_tone(rel)}">{fmt.signed(rel * 100)} pts</b><small>{_pct(ab)}</small></td>')
        cls = ' class="db-base"' if name == "S&P 500" else ""
        body.append(f"<tr{cls}><th>{html.escape(name)}</th>{''.join(cells)}</tr>")
    return (f'<table class="db-size"><thead><tr><th>Against the S&P 500</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')




def _churn_row(record: dict | None, planned: int, held: int) -> str:
    """How much the next rebalance changes, against the record's months (TODO S110, item 5)."""
    books = (record or {}).get("month_books") or {}
    bought = [int((b["Action"] == "Bought").sum()) for k, b in sorted(books.items())[1:]
              if hasattr(b, "columns") and "Action" in b.columns]
    if not bought:
        return ""
    avg = sum(bought) / len(bought)
    return (f"<dt>Churn</dt><dd>{planned} of {held} would change, against {avg:.0f} a month on average "
            f"since the record's second month ({min(bought)} to {max(bought)})</dd>")


def book_risk_html(res, as_of_record: pd.Timestamp | None) -> str:
    """"How risky is the book?" (book_risk; owner, 8 Nov 2026, TODO S110)."""
    from src.ui import formats as fmt

    # Figures as rows, label left and figure right on hairlines, the same as
    # the market questions' tables and the reference site (owner, 8 Nov 2026).
    small = res.tiers.get("S&P 600", 0.0)
    rows, lede = [], ""

    def row(label: str, figure: str, against: str = "", tone: str = "") -> None:
        rows.append(f'<tr><td>{html.escape(label)}</td><td class="{tone}">{html.escape(figure)}</td>'
                    f'<td class="mid">{html.escape(against)}</td></tr>')

    if res.beta is not None:
        lede = (f"The book as it stands moves about {res.beta:.2f} for each 1 of the S&P 500 but swings "
                f"{'more' if res.vol > res.bench_vol else 'less'}: {res.vol * 100:.1f}% a year against "
                f"{res.bench_vol * 100:.1f}%. {small * 100:.0f}% of it is in small caps (the S&P 600)"
                + (f", and {res.cash * 100:.0f}% is in cash." if getattr(res, "cash", 0.0) > 0.0005 else "."))
        row("Volatility, a year", f"{res.vol * 100:.1f}%", f"{res.bench_vol * 100:.1f}%")
    if res.drawdown is not None:
        when = (f"Drawdown at the {as_of_record:%-d %b} month-end" if as_of_record is not None
                else "Drawdown at the last month-end")
        bdd = fmt.pct(res.bench_drawdown) if res.bench_drawdown is not None else ""
        row(when, fmt.pct(res.drawdown), bdd, "down" if res.drawdown < 0 else "")
        row("Worst drawdown since the record began, daily", fmt.pct(res.max_drawdown))
    for t in ("S&P 500", "S&P 400", "S&P 600", "Outside"):
        if res.tiers.get(t):
            row(f"Weight in the {t}" if t != "Outside" else "Weight outside these indices", f"{res.tiers[t] * 100:.0f}%")
    # Cash is part of the book, and it is why the beta above is what it is
    # (audit C-L2): under the six-monthly reset a buy short of cash simply
    # buys fewer shares and the rest stays in cash.
    if getattr(res, "cash", 0.0) > 0.0005:
        row("Held in cash", f"{res.cash * 100:.0f}%")
    if len(res.exit_days):
        slow, days = res.exit_days.index[0], float(res.exit_days.iloc[0])
        row(f"Slowest exit, {slow}", f"{days:.2f} days" if days < 10 else f"{days:.0f} days")
    gaps = "".join(f'<p class="db-note">Left out: {html.escape(g)}.</p>' for g in res.gaps)
    head = (f'<div class="db-big">{res.beta:.2f}<span>beta against the S&P 500, {res.sessions} sessions</span></div>'
            if res.beta is not None else "")
    table = ('<table class="db-fig"><thead><tr><th scope="col">The book</th><th scope="col">Now</th>'
             f'<th scope="col">S&P 500</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')
    return head + (f'<p class="db-lede">{html.escape(lede)}</p>' if lede else "") + table + gaps


def render_dashboard_view(rank_df: pd.DataFrame, adj_close: pd.DataFrame,
                          benchmark_close: pd.Series | None, system: str = "750",
                          volume: pd.DataFrame | None = None,
                          book_rank_df: pd.DataFrame | None = None) -> None:
    """``book_rank_df``: the model book's own ranking, where the reader's differs."""
    book_rank_df = rank_df if book_rank_df is None else book_rank_df
    cfg = TRACK_RECORD_CONFIG
    rules = Rules(buffer_n=int(cfg["buffer_n"]), high_pct=float(cfg["high_pct"]))
    as_of = (pd.Timestamp(adj_close.index[-1]) if adj_close is not None and len(adj_close)
             else pd.Timestamp(ny_now().date()))
    check, fill = next_rebalance(as_of)
    final = signal_is_final(as_of, check)

    with st.spinner("Loading the model book…"):
        book, record = current_book(adj_close, benchmark_close, system)
    symbols = [] if book is None or book.empty else book["Symbol"].tolist()
    meta = (record or {}).get("live_meta") or {}
    mtd = pd.to_numeric(meta.get("strategy_mtd"), errors="coerce")
    bench_mtd = pd.to_numeric(meta.get("benchmark_mtd"), errors="coerce")

    if not symbols:
        kit.page_head("Dashboard", f"Closes of {as_of:%-d %b %Y}.")
        kit.note("No model book yet.", "The book forms once the strategy has its price history.")
        return

    a = assess(book_rank_df, symbols, rules, prices=adj_close, membership=membership_for(system))
    plan = plan_rebalance(book_rank_df, symbols, top_n=int(cfg["top_n"]), buffer_n=rules.buffer_n,
                          stock_cap=float(cfg["stock_cap"]), sector_cap=float(cfg["sector_cap"]), assessed=a)
    held = a[a["Symbol"].isin(plan.holds)]
    n_watch = int(held["status"].eq(WATCH).sum())

    _title, _sub = headline_parts(mtd, bench_mtd, n_watch, len(plan.sells), check, plan.leaving,
                                  fill=fill if final else None)
    kit.headline(f"Dashboard · closes of {as_of:%-d %b %Y}", _title, _sub)
    # "On this page", as on Breadth (owner, 8 Nov 2026). Filled in at the end,
    # with only the sections that were drawn, so no link points at nothing.
    nav_slot = st.empty()

    # The market in three questions, under the book's own line (owner, 7 Nov:
    # tipsheet's question pages as the model, from the data the app holds).
    levels, bench = fetch_index_levels(), nse_benchmarks()
    size_ok = False
    if levels is not None and bench is not None and "sp500" in bench:
        size_ok, _ = sl.cross_check(levels, bench["sp1500"])
    nifty500 = (benchmark_close if benchmark_close is not None and len(benchmark_close)
                else _series_of(bench, "bench_tr"))
    # Sizes with dividends in the answers and the table; the strip quotes the indices.
    totals = fetch_total_levels()
    total_ok = totals is not None and size_ok and sl.cross_check(totals, bench["sp1500"])[0]
    _strip = {"S&P 500": nifty500} if nifty500 is not None else {}
    _strip.update(size_closes(levels, size_ok))
    if _strip:
        st.html(market_strip_html(_strip))
    # Paresh's NSE sector-index rotation has no US counterpart in our data.
    sectors = None
    drawn = render_market_questions(rank_df, adj_close, nifty500, size_closes(totals, total_ok), sectors)

    # Two columns, each a stack, so a short block never leaves a hole beside
    # a long one (owner, 7 Nov: "unnecessary white spaces and large gaps").
    # Left: the book's risk; right: the next rebalance, then size leadership
    # (industries are in "What is leading?" above). A phone shows the left
    # stack first, which is the order of importance.
    page = st.container(key="db_page")
    left, right = page.columns([1.45, 1], gap="large")
    top_l, top_r = left, right
    low_l = right

    with top_l, kit.card("Book at risk", "db_risk", "least room first"):
        st.html(_at_risk_html(a, rules))
        kit.caption_link(f"Room is how far the price can fall, or the rank slip, before a rule is "
                         f"broken; a full rank buffer ({rules.buffer_n} places) counts as a "
                         f"{RANK_SCALE:.0%} fall.", page_href("actions"), f"All {len(symbols)} holdings on Actions")

    with top_l, kit.card("How risky is the book?", "db_bookrisk", "the whole book, not one holding"):
        from src.core.config import MODEL_BOOK_CAPITAL
        from src.engine import book_risk as br

        nse = nse_benchmarks()
        n500 = nse["bench_tr"] if nse is not None and "bench_tr" in nse else benchmark_close
        eq = (record or {}).get("equity_curve")
        res = br.book_risk(book.set_index("Symbol")["Weight %"], adj_close, n500, eq, volume,
                           MODEL_BOOK_CAPITAL)
        eq_series = pd.Series(eq).dropna() if eq is not None else pd.Series(dtype=float)
        eq_end = pd.Timestamp(eq_series.index[-1]) if len(eq_series) else None
        st.html(book_risk_html(res, eq_end))
        kit.caption(f"Beta and volatility: today's book at today's weights over the last {br.WINDOW} sessions, "
                    "against the S&P 500's daily returns. Size: today's S&P 500, 400 and 600 lists. Drawdown: the "
                    "record's equity, to its last month-end. Exit: a position's value at the model book's "
                    f"capital over {br.PARTICIPATION:.0%} of its 20-day average traded value; that share is a "
                    "common rule of thumb, an assumption, not a measured figure.")

    n_sess = _sessions_between(as_of, check)
    with top_r, kit.card("Next rebalance", "db_next", "final: the month has closed" if final else "if the month ended today"):
        st.html(
            '<dl class="db-kv">'
            f'<dt>Check</dt><dd>{_day(check, weekday=True)} close'
            + ('' if final else f', {n_sess} session{"s" if n_sess != 1 else ""} away') + '</dd>'
            f'<dt>Fill</dt><dd>{_day(fill, weekday=True)}</dd>'
            f'<dt>Sell</dt><dd>{_names(plan.sells)}</dd>'
            + (f'<dt>Leaving</dt><dd>{_names(plan.leaving)}, nothing to sell</dd>' if plan.leaving else '')
            + f'<dt>Buy</dt><dd>{_names(plan.buys)}</dd>'
            f'<dt>Next in line</dt><dd>{_names(plan.next_in_line)}</dd>'
            f'{_churn_row(record, len(plan.buys), len(symbols))}'
            '</dl>')
        kit.caption_link("The same plan as Actions, from today's ranking and the model book's rules.",
                         page_href("actions"), "Actions")

    size_drawn = False
    with low_l, kit.card("Size leadership", "db_size", "dividends included; the funds SPY, IJH, IJR"):
        res = None
        if totals is None or bench is None or "sp1500_total" not in bench:
            kit.caption("Index levels are not available right now, so this table is left out.")
        else:
            ok, why = sl.cross_check(totals, bench["sp1500_total"])
            res = sl.size_leadership(totals, bench["sp1500_total"]) if ok else None
            if not ok:
                kit.caption(f"Left out: the index file failed its check ({why}).")
            elif res is None:
                kit.caption("Left out: the index file does not cover every size index yet.")
        if res is not None:
            size_drawn = True
            line = sl.headline(res)
            if line:
                st.html(f'<p class="db-lede">{html.escape(line)}</p>')
            st.html(_size_html(res))
            stale = (as_of - res.end).days > 7
            kit.caption(f"To {res.end:%-d %b %Y}"
                        + (" (older than the latest prices)" if stale else "")
                        + "; bold figures are against the S&P 500, small ones the index's own move. "
                        + f"{why}." + (f" Source: {', '.join(res.sources)}." if res.sources else ""))

    # S91 (owner, 7 Nov: "build it"): momentum health under the book's risk,
    # flows under size leadership.
    from src.ui.views import dashboard_panels
    dashboard_panels.render(kit, top_l, low_l)
    # Desktop reading order: the questions, then each column's top block, then the rest.
    nav_slot.html(page_nav_html(drawn + [
        ("s-db_risk", "Book at risk"), ("s-db_bookrisk", "How risky is the book?"), ("s-db_next", "Next rebalance")]
        + [
        ("s-db_mh", "Momentum health"), ("s-db_qual", "How many stocks qualify?")]
        + ([("s-db_size", "Size leadership")] if size_drawn else [])))

    render_data_quality_footer(
        total_stocks=len(rank_df),
        gap_count=gap_count(rank_df),
        short_count=int((rank_df.get("Short History", pd.Series()) == "Yes").sum()),
    )
