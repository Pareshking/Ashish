"""Current model Portfolio view.

Portfolio is an accounting/presentation view of the Track Record's canonical
current book. It does not select stocks or calculate a competing model book.
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import streamlit as st

from src.core.config import MODEL_BOOK_CAPITAL
from src.core.market_time import ny_now
from src.engine.extra_universe import SYSTEM_750
from src.engine.systems import inception, ledger_path
from src.engine.track_record import build_combined_grid, load_ledger
from src.loaders.price_loader import fetch_benchmark_history
from src.ui import page_kit as kit
from src.ui import system_param
from src.engine.exit_watch import unranked
from src.ui.canonical_book import current_book
from src.ui.components import _render_calendar_returns, gap_count, render_data_quality_footer
from src.ui.charts import render_correlation_heatmap
from src.ui.theme import render_saas_table
from src.ui.views.qualified_view import correlation, correlation_note
from src.ui.views.track_record_view import render_record_sections
from src.ui import formats as _fmt

PORTFOLIO_STARTING_CAPITAL = MODEL_BOOK_CAPITAL


def live_month_state(live_period: str | None, today: pd.Timestamp | None = None) -> str:
    """Is the latest marked month still running, or closed but not yet frozen?

    "mtd"     the marked month is the calendar month in New York now.
    "closed"  the calendar has moved on (1 Oct, with the 30 Sep close the
              latest price): the marked month is finished, but the Track
              Record freezes it only in the first days of the next month.
    "none"    nothing is marked.

    Presentation only: the ledger, the book and every return are unchanged.
    """
    if not live_period:
        return "none"
    now = pd.Timestamp(today if today is not None else ny_now().date())
    return "mtd" if pd.Period(live_period, freq="M") >= now.to_period("M") else "closed"


def _month_labels(live_period: str | None, state: str, today: pd.Timestamp | None = None) -> dict:
    """The words for the marked month and for the month now running."""
    now = pd.Timestamp(today if today is not None else ny_now().date())
    marked = pd.Period(live_period, freq="M").strftime("%b") if live_period else ""
    if state == "closed":
        return {
            "prefix": f"{marked} (closed)",
            "badge": "CLOSED",
            "next": f"{now.to_period('M').strftime('%b')} MTD",
        }
    return {"prefix": f"{marked} MTD" if marked else "MTD", "badge": "MTD", "next": ""}


def _no_return_clause(labels: dict) -> str:
    marked = labels["prefix"].split(" ")[0]
    return (f" {marked} MTD has no return yet: the new book was bought at the first close of "
            "the month and starts accruing the next session.")


def _calendar_note(labels: dict, live_period: str | None, state: str, pending: bool = False) -> str:
    """A note under the calendar only when the live month needs one (owner, 2026-10-07:
    the quarter / FY convention and "live month-to-date" are not needed)."""
    if not live_period:
        return ""
    marked = labels["prefix"].split(" ")[0]
    if state == "closed":
        return f"{marked} is closed, not yet frozen."
    if pending:
        return _no_return_clause(labels).strip()
    return ""


def _benchmark_returns_from_daily(
    benchmark_close: pd.Series | None,
    as_of: pd.Timestamp,
    inception_date: pd.Timestamp,
) -> tuple[float, float, float]:
    """Calculate benchmark day, MTD and inception returns from daily closes.

    These are presentation/accounting facts, not backtest outputs. Every value
    is measured from the same canonical S&P 500 daily series and the same
    portfolio as-of session.
    """
    if benchmark_close is None or benchmark_close.empty or pd.isna(as_of):
        return np.nan, np.nan, np.nan
    s = pd.to_numeric(benchmark_close, errors="coerce").dropna().sort_index()
    s = s.loc[:pd.Timestamp(as_of)]
    if len(s) < 2:
        return np.nan, np.nan, np.nan

    day = float(s.iloc[-1] / s.iloc[-2] - 1.0)
    if isinstance(inception_date, pd.Period):
        inception_ts = inception_date.start_time.normalize()
    else:
        inception_ts = pd.Timestamp(inception_date).normalize()
    # From the close of the first fill -- the first session of the inception
    # month, when the first book was bought -- as the record counts. The last
    # close before it (31 Dec for a January start) added a day the strategy
    # was not invested: +0.16% on 12 Oct 2026, so -8.4% here beside the
    # record's -7.6% (owner, 12 Oct 2026).
    from_fill = s.loc[s.index >= inception_ts]
    inception_base = float(from_fill.iloc[0]) if not from_fill.empty else float(s.iloc[0])
    total = float(s.iloc[-1] / inception_base - 1.0) if inception_base > 0 else np.nan

    # Month to date from the previous month's last close, as the record's live
    # month now is; in the inception month, from the first fill.
    month_start = pd.Timestamp(as_of).normalize().replace(day=1)
    prior_month = s.loc[s.index < month_start]
    if month_start <= inception_ts or prior_month.empty:
        mtd_base = inception_base
    else:
        mtd_base = float(prior_month.iloc[-1])
    mtd = float(s.iloc[-1] / mtd_base - 1.0) if np.isfinite(mtd_base) and mtd_base > 0 else np.nan
    return day, mtd, total


# The "industry" of a holding that no longer trades (bought out or delisted).
ENDED_LABEL = "Cash (no longer priced)"


def build_portfolio_tracker(
    book: pd.DataFrame,
    rank_df: pd.DataFrame,
    capital: float,
    prices: pd.DataFrame | None = None,
    equity_curve: pd.Series | None = None,
) -> pd.DataFrame:
    """Enrich the canonical Track Record book with portfolio accounting.

    Membership and target weights come only from the canonical book. Ranking
    data supplies labels/current observations; prices are used only for day-P&L.
    When the account equity curve is supplied, new positions are sized from the
    account value immediately before their fill, and current weights are marked
    against the same account value shown in performance history.
    """
    if book is None or book.empty:
        return pd.DataFrame()

    out = book.copy()
    lookup = (
        rank_df.drop_duplicates("Symbol").set_index("Symbol")
        if rank_df is not None and not rank_df.empty
        else pd.DataFrame()
    )

    def mapped(column: str, default=np.nan):
        if isinstance(lookup, pd.DataFrame) and column in lookup.columns:
            return out["Symbol"].map(lookup[column])
        return pd.Series(default, index=out.index)

    out["Company"] = mapped("Company Name", "").replace("", np.nan).fillna(
        mapped("Company", "").replace("", np.nan)
    ).fillna(out["Symbol"])
    # For S&P 500, Industry is the canonical NSE industry taxonomy.  The
    # app may also carry TradingView sector/industry fields for other systems,
    # but Portfolio exposure must not silently replace the NSE taxonomy here.
    out["Sector / Industry"] = mapped("Industry", "—").replace(["", "—"], np.nan).fillna("Not in the index now")
    if "Price Ended" in out.columns:
        # A stock bought out or delisted is cash, not a sector.
        out.loc[out["Price Ended"].notna(), "Sector / Industry"] = ENDED_LABEL
    out["Current Rank"] = pd.to_numeric(mapped("Rank"), errors="coerce")
    out["Market Cap ($B)"] = pd.to_numeric(mapped("Market Cap ($B)"), errors="coerce")

    for months in (1, 3, 6, 12):
        out[f"{months}M Return"] = pd.to_numeric(
            mapped(f"{months}M Return"), errors="coerce"
        )

    out["Target Weight %"] = pd.to_numeric(out["Weight %"], errors="coerce").fillna(0.0)
    # Shares are fixed at the original fill. A later rebalance may change the
    # target weight of a retained holding, but must never retroactively resize
    # its historical entry quantity.
    entry_weight = (
        pd.to_numeric(out["Entry Weight %"], errors="coerce")
        if "Entry Weight %" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    out["Entry Weight %"] = entry_weight.where(entry_weight.notna(), out["Target Weight %"])
    out["Entry Price"] = pd.to_numeric(out["Entry Price"], errors="coerce")
    out["Current Price"] = pd.to_numeric(out["Price Now"], errors="coerce")
    entry = pd.to_datetime(out["Entry Date"], errors="coerce")

    # The account compounds between rebalances. Size a position from account
    # equity immediately before its fill, rather than repeatedly pretending
    # every month's holdings were bought with the original starting capital.
    # The baseline point before inception ensures the first book starts at the
    # configured starting capital. Keep the fixed-capital fallback for callers
    # that only use this helper in isolated presentation tests.
    curve = pd.Series(dtype=float)
    if isinstance(equity_curve, pd.Series) and not equity_curve.empty:
        curve = pd.to_numeric(equity_curve, errors="coerce").dropna().sort_index()

    def _capital_before_fill(fill_date) -> float:
        if pd.isna(fill_date) or curve.empty:
            return float(capital)
        prior = curve.loc[curve.index < pd.Timestamp(fill_date)]
        return float(prior.iloc[-1]) if not prior.empty else float(capital)

    out["Capital at Entry ($)"] = entry.map(_capital_before_fill).astype(float)
    # At every rebalance the model sets each holding to the weight it struck (back to the
    # target until the 30 Nov 2026 signal; from then a kept name keeps its drifted weight up
    # to 15%), so the shares held today are those the latest fill left: account value before
    # that fill x the struck weight / price at that fill. Sizing a retained name from its first entry would
    # let winners outgrow the account (holdings above 100% of it, negative cash).
    fill = pd.to_datetime(book.attrs.get("fill_date"), errors="coerce")
    fill_px = pd.Series(np.nan, index=out.index)
    if pd.notna(fill) and prices is not None and not prices.empty:
        hist = prices.reindex(columns=out["Symbol"].tolist()).ffill().loc[:fill]
        if not hist.empty:
            fill_px = out["Symbol"].map(pd.to_numeric(hist.iloc[-1], errors="coerce"))
    if fill_px.notna().any():
        base = _capital_before_fill(fill)
        size_px = fill_px.where(fill_px.notna(), out["Entry Price"])
        # The curve holds month-ends, so `base` is the account before the last
        # close of the old book and before the fill's trading costs. Sized on
        # it, the book held more than the ledger's account (at $1M, cash
        # read -₹34,041; at ₹20 lakh, rounding down to whole shares hid it).
        # The account at the fill is today's ledger value over the book's
        # growth since the fill at its target weights.
        w = out["Target Weight %"] / 100.0
        now_px = out["Current Price"]
        ok = size_px.gt(0) & now_px.gt(0)
        # Only when the curve's last point is today's value (after the fill).
        if (not curve.empty and curve.index[-1] >= fill and ok.all()
                and 0 < w.sum() <= 1.0 + 1e-9):
            growth = float((w * now_px / size_px).sum()) + (1.0 - float(w.sum()))
            if growth > 0:
                base = float(curve.iloc[-1]) / growth
        out["Shares"] = (
            (base * out["Target Weight %"] / 100.0) / size_px.replace(0, np.nan)
        ).fillna(0.0).apply(np.floor).astype(int)
    else:
        out["Shares"] = (
            (out["Capital at Entry ($)"] * out["Entry Weight %"] / 100.0)
            / out["Entry Price"].replace(0, np.nan)
        ).fillna(0.0).apply(np.floor).astype(int)
    # Today's shares were set at the latest fill, so their honest base is the value
    # at that fill (owner, 8 Nov 2026: shares x the FIRST entry price made a trimmed
    # winner look small, CUPID Rs 2.56 lakh while it held Rs 6.85 lakh). Without a
    # fill price the shares were sized at entry and the two bases agree.
    basis_px = (size_px if fill_px.notna().any() else out["Entry Price"])
    out["Value at Rebalance ($)"] = (out["Shares"] * basis_px).round(0)
    out["Invested Value ($)"] = (out["Shares"] * out["Entry Price"]).round(0)
    out["Current Value ($)"] = (out["Shares"] * out["Current Price"]).round(0)
    out["P&L ($)"] = (out["Current Value ($)"] - out["Invested Value ($)"]).round(0)
    out["P&L since Rebalance ($)"] = (out["Current Value ($)"] - out["Value at Rebalance ($)"]).round(0)
    out["P&L %"] = np.where(
        out["Invested Value ($)"] > 0,
        out["P&L ($)"] / out["Invested Value ($)"] * 100.0,
        np.nan,
    )

    total_invested = float(out["Invested Value ($)"].sum())
    total_current = float(out["Current Value ($)"].sum())
    total_value = (
        float(curve.iloc[-1])
        if not curve.empty and float(curve.iloc[-1]) > 0
        else total_current + max(float(capital) - total_invested, 0.0)
    )
    out["Weight %"] = np.where(
        total_value > 0, out["Current Value ($)"] / total_value * 100.0, 0.0
    )
    out["Weight Drift %"] = out["Weight %"] - out["Target Weight %"]

    as_of = pd.to_datetime(book.attrs.get("as_of"), errors="coerce")
    if pd.isna(as_of):
        as_of = pd.Timestamp.now().normalize()
    out["Holding Days"] = (as_of - entry).dt.days.fillna(0).astype(int)

    if prices is not None and not prices.empty and len(prices.index) >= 2:
        p = prices.reindex(columns=out["Symbol"].tolist()).ffill()
        prev = pd.to_numeric(p.iloc[-2], errors="coerce")
        curr = pd.to_numeric(p.iloc[-1], errors="coerce")
        out["Day P&L ($)"] = out.apply(
            lambda r: float(r["Shares"]) * (
                float(curr.get(r["Symbol"], np.nan))
                - float(prev.get(r["Symbol"], np.nan))
            )
            if pd.notna(curr.get(r["Symbol"], np.nan))
            and pd.notna(prev.get(r["Symbol"], np.nan))
            else np.nan,
            axis=1,
        )
        out["Previous Value ($)"] = out.apply(
            lambda r: float(r["Shares"]) * float(prev.get(r["Symbol"], np.nan))
            if pd.notna(prev.get(r["Symbol"], np.nan)) else np.nan,
            axis=1,
        )
        out["Day P&L %"] = np.where(
            out["Previous Value ($)"] > 0,
            out["Day P&L ($)"] / out["Previous Value ($)"] * 100.0,
            np.nan,
        )
    else:
        out["Day P&L ($)"] = np.nan
        out["Previous Value ($)"] = np.nan
        out["Day P&L %"] = np.nan

    out["Status"] = "Held"
    # Current Book is presented by open-position P&L %: strongest return first.
    # Sort the numeric field, not its formatted display string.
    return out.sort_values(
        ["P&L %", "Symbol"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def _daily_path(replay: pd.Series | None, months: dict, key: str, capital: float) -> pd.Series:
    """Daily account value through the frozen months.

    The ledger gives one return per month; the backtest replay gives the path inside it.
    Each month's replay path is bent so it ends exactly on the ledger's month return
    (frozen months are the record), then chained from the previous month-end value.
    A month the replay does not cover contributes only its month-end point.
    """
    ordered = sorted(months)
    if not ordered:
        return pd.Series(dtype=float)
    rp = pd.to_numeric(replay, errors="coerce").dropna() if replay is not None else pd.Series(dtype=float)
    if not rp.empty:
        rp = rp[~rp.index.duplicated()].sort_index()
    first = pd.Period(ordered[0], freq="M")
    dates = [first.start_time - pd.Timedelta(days=1)]
    values = [float(capital)]
    value = float(capital)
    for m in ordered:
        period = pd.Period(m, freq="M")
        ret = pd.to_numeric((months[m] or {}).get(key), errors="coerce")
        end_value = value * (1.0 + float(ret)) if pd.notna(ret) else value
        days = rp.loc[period.start_time:period.end_time] if not rp.empty else rp
        before = rp.loc[:period.start_time - pd.Timedelta(days=1)] if not rp.empty else rp
        prev = float(before.iloc[-1]) if not before.empty else (float(days.iloc[0]) if len(days) else np.nan)
        if len(days) >= 2 and np.isfinite(prev) and prev > 0 and pd.notna(ret):
            ratio_end = float(days.iloc[-1]) / prev
            fix = (1.0 + float(ret)) / ratio_end if ratio_end > 0 else 1.0
            n = len(days)
            for k, (d, v) in enumerate(days.items(), start=1):
                dates.append(pd.Timestamp(d))
                values.append(value * (float(v) / prev) * fix ** (k / n))
            values[-1] = end_value
        else:
            dates.append(period.end_time)
            values.append(end_value)
        value = end_value
    return pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)


def build_portfolio_history(
    record: dict,
    capital: float,
    ledger: dict | None = None,
    live_meta: dict | None = None,
    today: pd.Timestamp | None = None,
) -> dict:
    """Build frozen history plus the current live month-to-date point."""
    months = (ledger or {}).get("months", {})
    ordered = sorted(months)
    strategy_value = float(capital)
    benchmark_value = float(capital)
    equity_dates = []
    equity_rows = []
    benchmark_dates = []
    benchmark_rows = []
    monthly_rows = []
    monthly_grid_rows = []
    if ordered:
        first = pd.Period(ordered[0], freq="M")
        base = first.start_time - pd.Timedelta(days=1)
        equity_dates.append(base)
        equity_rows.append(strategy_value)
        benchmark_dates.append(base)
        benchmark_rows.append(benchmark_value)
        for key in ordered:
            entry = months[key] or {}
            s_ret = pd.to_numeric(entry.get("strategy"), errors="coerce")
            b_ret = pd.to_numeric(entry.get("benchmark"), errors="coerce")
            if pd.notna(s_ret):
                strategy_value *= 1.0 + float(s_ret)
            if pd.notna(b_ret):
                benchmark_value *= 1.0 + float(b_ret)
            period = pd.Period(key, freq="M")
            equity_dates.append(period.end_time)
            equity_rows.append(strategy_value)
            benchmark_dates.append(period.end_time)
            benchmark_rows.append(benchmark_value)
            monthly_rows.append({
                "Month": period.strftime("%b %Y"),
                "Period": key,
                "Strategy Net": float(s_ret) if pd.notna(s_ret) else np.nan,
                "Benchmark": float(b_ret) if pd.notna(b_ret) else np.nan,
                "Alpha vs Benchmark": float(s_ret - b_ret) if pd.notna(s_ret) and pd.notna(b_ret) else np.nan,
                "Origin": "Recorded" if entry.get("origin") == "recorded" else "Backfilled",
                "Universe": "Point-in-time" if entry.get("universe") == "point_in_time" else "Current list",
                "Frozen On": entry.get("finalized_on") or "—",
                "Priced From": entry.get("data_as_of") or "—",
                "Config": entry.get("config") or "—",
            })
    equity = pd.Series(equity_rows, index=pd.DatetimeIndex(equity_dates), dtype=float)
    benchmark = pd.Series(benchmark_rows, index=pd.DatetimeIndex(benchmark_dates), dtype=float)

    monthly_grid_rows = list(monthly_rows)
    live_period_key = None
    live_mtd = {"strategy": np.nan, "benchmark": np.nan}

    # The ledger deliberately stops at the last closed month. Portfolio must
    # also show the current live month-to-date point, otherwise its
    # "since-inception" figure lags the same live record used by Track Record.
    live_meta = live_meta or {}
    live_s = pd.to_numeric(live_meta.get("strategy_mtd"), errors="coerce")
    live_b = pd.to_numeric(live_meta.get("benchmark_mtd"), errors="coerce")
    live_mtd["strategy"] = live_s
    live_mtd["benchmark"] = live_b
    live_period_raw = live_meta.get("mtd_period")
    if live_period_raw and not pd.notna(live_s):
        # The first session of a month: the new book is bought at its close, so there is a
        # month and a book but no return yet. Name the month so the page says so, and add
        # no point to the equity curve or the calendar grid.
        live_period_key = str(pd.Period(live_period_raw, freq="M"))
    if pd.notna(live_s) and live_period_raw:
        live_period = pd.Period(live_period_raw, freq="M")
        live_period_key = str(live_period)
        live_state = live_month_state(live_period_key, today)
        live_end = live_period.end_time
        if live_end > equity.index[-1] if not equity.empty else True:
            base_value = float(equity.iloc[-1]) if not equity.empty else float(capital)
            base_benchmark = float(benchmark.iloc[-1]) if not benchmark.empty else float(capital)
            equity = pd.concat([equity, pd.Series([base_value * (1.0 + float(live_s))], index=[live_end])])
            if pd.notna(live_b):
                benchmark = pd.concat([benchmark, pd.Series([base_benchmark * (1.0 + float(live_b))], index=[live_end])])
            if pd.notna(live_s) or pd.notna(live_b):
                monthly_grid_rows.append({
                    "Month": live_period.strftime("%b %Y"),
                    "Period": str(live_period),
                    "Strategy Net": float(live_s) if pd.notna(live_s) else np.nan,
                    "Benchmark": float(live_b) if pd.notna(live_b) else np.nan,
                    "Alpha vs Benchmark": float(live_s - live_b) if pd.notna(live_s) and pd.notna(live_b) else np.nan,
                    "Origin": "Live MTD" if live_state == "mtd" else "Closed, awaiting freeze",
                    "Universe": "Current list",
                    "Frozen On": "—",
                    "Priced From": live_meta.get("as_of") or "—",
                    "Config": "Live month-to-date" if live_state == "mtd" else "Closed month, not yet frozen",
                })
    equity_daily = _daily_path(record.get("equity_curve"), months, "strategy", capital)
    benchmark_daily = _daily_path(record.get("benchmark"), months, "benchmark", capital)
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    closed = record.get("closed_trades")
    tradebook = record.get("tradebook")
    return {
        "equity": equity,
        "benchmark": benchmark,
        "equity_daily": equity_daily,
        "benchmark_daily": benchmark_daily,
        "drawdown": drawdown,
        "max_drawdown": float(drawdown.min()) if not drawdown.empty else float("nan"),
        "monthly": pd.DataFrame(monthly_rows),
        "monthly_grid": pd.DataFrame(monthly_grid_rows),
        "mtd_period": live_period_key,
        "mtd_state": live_month_state(live_period_key, today),
        # Account-level cumulative returns are derived from the exact equity
        # series displayed on this page. They therefore chain the same frozen
        # months plus the same live/closed-awaiting-freeze month as Track Record.
        "strategy_total_return": (
            float(equity.iloc[-1] / capital - 1.0)
            if not equity.empty and capital > 0 else np.nan
        ),
        "benchmark_total_return": (
            float(benchmark.iloc[-1] / capital - 1.0)
            if not benchmark.empty and capital > 0 else np.nan
        ),
        "strategy_mtd": float(live_mtd["strategy"]) if pd.notna(live_mtd["strategy"]) else np.nan,
        "benchmark_mtd": float(live_mtd["benchmark"]) if pd.notna(live_mtd["benchmark"]) else np.nan,
        "trades": closed.copy() if isinstance(closed, pd.DataFrame) else pd.DataFrame(),
        "tradebook": tradebook.copy() if isinstance(tradebook, pd.DataFrame) else pd.DataFrame(),
    }

def _daily_with_live(history: dict, table: pd.DataFrame, prices: pd.DataFrame | None, meta: dict,
                     benchmark_close: pd.Series | None, value: float, current: float):
    """The daily curves: frozen months, then the live month from today's holdings.

    The live month is the sized holdings marked each session since the latest fill, plus
    the cash residual, so its last point is the account value shown at the top.
    Falls back to the month-end curve if no daily path exists.
    """
    eq = history["equity_daily"]
    bm = history["benchmark_daily"]
    if len(eq) < 2:
        return history["equity"], history["benchmark"]
    fill = pd.to_datetime(meta.get("fill_date"), errors="coerce")
    if pd.notna(fill) and prices is not None and not prices.empty and not table.empty:
        px = prices.reindex(columns=table["Symbol"].tolist()).ffill().loc[fill:]
        px = px[px.index > eq.index[-1]]
        if len(px):
            shares = table.set_index("Symbol")["Shares"].reindex(px.columns).fillna(0.0)
            cash = float(value) - float(current)
            live = (px * shares).sum(axis=1) + cash
            # The table marks today's holdings at their current price, the
            # store at its adjusted close; the two differ in the paise, which
            # read as ₹28,27,941 under the chart against ₹28,27,942 above it
            # (audit F11). Today's point is the account value itself.
            if px.index[-1] == prices.index[-1]:
                live.iloc[-1] = float(value)
            eq = pd.concat([eq, live])
            if benchmark_close is not None and len(benchmark_close):
                bc = pd.to_numeric(benchmark_close, errors="coerce").dropna()
                base = bc.loc[:history["equity_daily"].index[-1]]
                if len(base) and len(bm):
                    ratio = bc.reindex(live.index, method="ffill") / float(base.iloc[-1])
                    bm = pd.concat([bm, (ratio * float(bm.iloc[-1])).dropna()])
    return eq[~eq.index.duplicated()], bm[~bm.index.duplicated()]


def render_portfolio_view(calc, rank_df: pd.DataFrame) -> None:
    """Render the canonical $1M model portfolio as a portfolio dashboard.

    It takes no Configuration limits: the book is the track record's, run on
    its pinned settings (TRACK_RECORD_CONFIG), whatever the sliders say.
    """
    capital = PORTFOLIO_STARTING_CAPITAL
    system = system_param.current() or SYSTEM_750
    prices = getattr(calc, "prices", pd.DataFrame())
    benchmark_close = fetch_benchmark_history(period="5y")

    try:
        book, record = current_book(prices, benchmark_close, system)
    except (ValueError, KeyError) as exc:
        st.error(f"Canonical Track Record book is invalid: {exc}")
        return
    if book.empty:
        kit.empty("No current model book", "for this system yet.")
        return

    meta = record.get("live_meta", {}) or {}
    book.attrs["as_of"] = meta.get("as_of")
    book.attrs["fill_date"] = meta.get("fill_date")

    # The whole Portfolio page must describe one market session. The canonical
    # Track Record sets the common strategy/benchmark as-of date; every
    # benchmark reading below is clipped to that same date.
    _common_as_of = pd.to_datetime(meta.get("as_of"), errors="coerce")
    if pd.notna(_common_as_of):
        # The canonical book may deliberately stop before the newest raw price
        # row. Keep every Portfolio-derived reading on that same session:
        # current marks, day P&L, correlation and performance charts all use
        # this clipped frame rather than silently mixing dates.
        prices = prices.loc[:_common_as_of]
        if benchmark_close is not None:
            benchmark_close = pd.to_numeric(benchmark_close, errors="coerce").dropna()
            benchmark_close = benchmark_close.loc[:_common_as_of]

    try:
        ledger = load_ledger(ledger_path(system), inception(system))
    except (ValueError, OSError) as exc:
        st.error(f"Portfolio Track Record could not be read: {exc}")
        return

    history = build_portfolio_history(record, capital, ledger, meta)
    equity = history["equity"]
    table = build_portfolio_tracker(book, rank_df, capital, prices, equity_curve=equity)
    if table.empty:
        kit.empty("The model book could not be sized.")
        return

    invested = float(table["Value at Rebalance ($)"].sum())
    current = float(table["Current Value ($)"].sum())
    # Total account value is sourced from the same compounded ledger/replay
    # series as Track Record. Cash is the residual after marking current
    # positions, so realized P&L from sold positions is not lost.
    value = float(equity.iloc[-1]) if not equity.empty else float(capital)
    cash = value - current
    pnl = current - invested
    pnl_pct = pnl / invested * 100.0 if invested else np.nan
    day_pnl = float(table["Day P&L ($)"].sum(skipna=True))
    previous_value = float(table["Previous Value ($)"].sum(skipna=True))
    day_pnl_pct = day_pnl / previous_value * 100.0 if previous_value > 0 else np.nan
    benchmark_day_pct, benchmark_mtd_daily, benchmark_total_daily = _benchmark_returns_from_daily(
        benchmark_close, _common_as_of, inception(system)
    )
    # Mark/fill dates remain available through live_meta and the canonical book;
    # the compact header no longer duplicates them.
    n_holdings = len(table)
    monthly_grid = history["monthly_grid"]
    mtd_period = history["mtd_period"]
    mtd_state = history["mtd_state"]
    labels = _month_labels(mtd_period, mtd_state)
    strategy_mtd = history["strategy_mtd"]
    # Benchmark return is calculated directly from the same daily S&P 500
    # closes used by the benchmark loader, never from backtest compounding.
    benchmark_mtd = benchmark_mtd_daily
    trades = history["trades"]
    tradebook = history["tradebook"]

    closed = trades[trades["Status"] == "Closed"] if not trades.empty and "Status" in trades.columns else trades
    closed_valid = closed[closed["Return %"].notna()] if not closed.empty and "Return %" in closed.columns else closed
    wins = int((closed_valid["Return %"] > 0).sum()) if not closed_valid.empty else 0
    losses = int((closed_valid["Return %"] < 0).sum()) if not closed_valid.empty else 0

    # Every other page states what it shows under its title (design audit,
    # 8 Nov 2026): Portfolio printed an empty line there.
    kit.page_head("Portfolio", "The model book as it stands, and what it has returned.")

    # Frozen Portfolio KPI design: six centered cards, with benchmark
    # comparisons shown as a second layer only where a comparable period exists.
    kit.readings([
        kit.Reading(
            "Portfolio value",
            _fmt.inr(value),
            f"Invested: {_fmt.inr(capital)}",
        ),
        kit.Reading(
            "Since inception",
            kit.pct(history["strategy_total_return"]),
            f"S&P 500 {kit.pct(benchmark_total_daily)}",
            "up" if history["strategy_total_return"] >= 0 else "down",
            # The book's whole record beside its figure (S99, owner, 8 Nov).
            kit.spark_img(history.get("equity_daily"), 110, 26, last=None),
        ),
        kit.Reading(
            "Since last rebalance",
            "—" if not np.isfinite(pnl_pct) else f"{_fmt.pct(pnl_pct, fraction=False)}",
            "",
            "" if not np.isfinite(pnl_pct) else ("up" if pnl >= 0 else "down"),
        ),
        kit.Reading(
            "Day P&L",
            "—" if not np.isfinite(day_pnl_pct) else f"{_fmt.pct(day_pnl_pct, fraction=False)}",
            f"S&P 500 {kit.pct(benchmark_day_pct)}",
            "up" if day_pnl_pct >= 0 else "down",
        ),
        kit.Reading("Cash / realised balance", _fmt.inr(cash)),
        kit.Reading(
            "MTD return",
            kit.pct(strategy_mtd),
            f"S&P 500 {kit.pct(benchmark_mtd)}",
            "up" if strategy_mtd >= 0 else "down",
        ),
    ], "Portfolio snapshot")
    # One canonical table; the columns users scan first come first.
    display_cols = [
        "Symbol", "Current Price", "P&L %", "P&L since Rebalance ($)", "Weight %", "Target Weight %",
        "Weight Drift %", "Day P&L ($)", "Day P&L %", "Current Value ($)", "Shares",
        "Entry Date", "Entry Price", "Value at Rebalance ($)", "Holding Days",
        "Rank at Rebalance", "Rank at Entry", "Current Rank", "1M Return",
        "Sector / Industry",
    ]
    current_view = table[[c for c in display_cols if c in table.columns]].copy()
    if "Entry Date" in current_view.columns:
        current_view["Entry Date"] = pd.to_datetime(current_view["Entry Date"], errors="coerce").dt.strftime("%-d %b %Y").fillna("—")
    for col in ("P&L %", "Weight %", "Target Weight %", "Weight Drift %", "1M Return"):
        if col in current_view.columns:
            current_view[col] = pd.to_numeric(current_view[col], errors="coerce")

    # "P&L %" is the price return since first entry (true per share); the rupee
    # figures run from the latest fill, where today's shares were set.
    # "Current Rank" is the place among all ranked stocks; Actions quotes the place
    # among the qualified (audit, 8 Nov 2026: ACUTAAS 47 here, #45 there).
    current_view = current_view.rename(columns={"P&L %": "Return since Entry %",
                                                "Current Rank": "Overall Rank Now"})
    # "On this page" (design audit, 9 Nov 2026): the page is over five
    # screens tall at 1400px with eight sections and had no jump list,
    # though kit.card already gives every card a stable id.
    kit.page_nav([
        ("s-portfolio_current", "Current book"),
        ("s-portfolio_exposure", "Industry exposure"),
        ("s-portfolio_equity", "Equity & drawdown"),
        ("s-portfolio_monthly", "Calendar returns"),
        ("s-portfolio_trades", "Trades"),
        ("s-portfolio_rebalances", "Rebalances"),
    ])

    with kit.card(
        "Current book",
        "portfolio_current",
        f"{n_holdings} positions",
    ):
        render_saas_table(current_view, max_height=620, variant="portfolio")
        # The same words Actions uses for the same holding.
        for sym in table.loc[table["Sector / Industry"] == ENDED_LABEL, "Symbol"]:
            said = unranked(sym, prices)
            if said:
                kit.caption(f"{sym}: {said[1]}.")

    sector = table.groupby("Sector / Industry", dropna=False).agg(
        Weight=("Weight %", "sum"), Holdings=("Symbol", "count")
    ).sort_values("Weight", ascending=False).reset_index()
    with kit.card("Industry exposure", "portfolio_exposure"):
        st.html(kit.bar_list([
            (f"{row['Sector / Industry']} ({int(row['Holdings'])})", float(row["Weight"]),
             f"{row['Weight']:.1f}%", False)
            for _, row in sector.iterrows()
        ], scale=max(float(sector["Weight"].max()) if not sector.empty else 0.0, 1.0)))

    # Collapsed, like Actions' "Buy candidates" (owner, 13 Oct). The reading
    # stays in the heading (owner, 2026-10-07), not in a caption below.
    _corr, _corr_mean = correlation(prices, table["Symbol"].tolist())
    _corr_label = ("How they move together · average "
                   f"{_corr_mean:.2f}, {correlation_note(_corr_mean)}" if _corr is not None
                   else "How they move together")
    with st.expander(_corr_label, expanded=False):
        if _corr is None:
            st.caption("Not enough price history to compare these holdings.")
        else:
            render_correlation_heatmap(_corr, table["Symbol"].tolist())

    # ── Performance: one card, equity and drawdown together ─────────────────
    with kit.card("Equity & drawdown", "portfolio_equity"):
        if equity.empty:
            kit.empty("No completed portfolio history yet.")
        else:
            mtd_gap = (strategy_mtd - benchmark_mtd
                       if np.isfinite(strategy_mtd) and np.isfinite(benchmark_mtd) else np.nan)
            month = labels["prefix"].split(" ")[0]
            eq_d, bm_d = _daily_with_live(history, table, prices, meta, benchmark_close, value, current)
            dd_d = eq_d / eq_d.cummax() - 1.0
            kit.metric_row([
                kit.Metric(f"{month} strategy", kit.pct(strategy_mtd)),
                kit.Metric(f"{month} S&P 500", kit.pct(benchmark_mtd)),
                kit.Metric(f"{month} alpha", kit.pts(mtd_gap)),
                # Daily closes, the drawdown line drawn below. The record's line
                # under the calendar gives the month-end figure (-9.9% against
                # this -13.5% on 6 Nov): both right, so each names its basis.
                kit.Metric("Max drawdown, daily", kit.pct(float(dd_d.min()), signed=False)),
            ], key="pf_equity")
            kit.equity_chart(
                eq_d.index, eq_d.tolist(),
                bm_d.reindex(eq_d.index, method="ffill").tolist() if not bm_d.empty else None,
                key="portfolio_equity_curve_v4",
                drawdown=dd_d.tolist(),
            )


    with kit.card("Calendar returns", "portfolio_monthly", "Strategy, S&P 500 and Alpha, per year"):
        grid = build_combined_grid(
            ledger,
            mtd_period=pd.Period(mtd_period, freq="M") if mtd_period else None,
            mtd_values={"strategy": strategy_mtd, "benchmark": benchmark_mtd,
                        "alpha": (strategy_mtd - benchmark_mtd
                                  if np.isfinite(strategy_mtd) and np.isfinite(benchmark_mtd) else None)},
        )
        if grid.empty:
            kit.empty("No monthly history yet.")
        else:
            _render_calendar_returns(grid)
            note = _calendar_note(labels, mtd_period, mtd_state,
                                  pending=bool(mtd_period) and not np.isfinite(strategy_mtd))
            if note:
                st.caption(note)

    # ── The frozen record: since inception, each month, provenance, the 3 systems ──
    render_record_sections(prices, benchmark_close, system, show_reconstruction_note=False)

    # ── Activity ────────────────────────────────────────────────────────────
    with kit.card("Trades", "portfolio_trades"):
        if trades.empty:
            kit.empty("No trades yet.")
        else:
            outcome = st.pills("Outcome", ["All", "Winners", "Losers", "Open"], default="All",
                               key="portfolio_trade_outcome_v3", label_visibility="collapsed")
            tv = trades.copy()
            if outcome == "Winners":
                tv = tv[tv["Return %"] > 0]
            elif outcome == "Losers":
                tv = tv[tv["Return %"] < 0]
            elif outcome == "Open":
                tv = tv[tv["Status"] == "Open"]
            cols = [c for c in ["Symbol", "Status", "Entry Date", "Entry Price", "Exit Date",
                                "Exit Price", "Return %", "Holding (Days)", "Reason for Exit"]
                    if c in tv.columns]
            render_saas_table(tv[cols], max_height=600)
            st.caption(f"{len(closed_valid)} closed · {wins} winners · {losses} losers")

    with kit.card("Rebalances", "portfolio_rebalances"):
        if tradebook.empty:
            kit.empty("No rebalances yet.")
        else:
            action = st.pills("Action", ["All", "Buy", "Sell", "Hold"], default="All",
                              key="portfolio_rebalance_action_v3", label_visibility="collapsed")
            rv = tradebook.copy()
            if action in ("Buy", "Sell", "Hold"):
                rv = rv[rv["Action"].str.contains(action.upper(), na=False)]
            cols = [c for c in ["Period", "Action", "Symbol", "Price", "Weight %", "Return %",
                                "Reason / Signal"] if c in rv.columns]
            render_saas_table(rv[cols], max_height=600)

    with st.popover("Export", icon=":material/download:"):
        st.download_button("Holdings CSV", table.to_csv(index=False).encode(),
                           f"portfolio_{ny_now():%Y%m%d}.csv", "text/csv", key="dl_port_csv_v3")
        if not trades.empty:
            st.download_button("Trades CSV", trades.to_csv(index=False).encode(),
                               f"portfolio_trades_{ny_now():%Y%m%d}.csv", "text/csv",
                               key="dl_port_trades_csv_v3")
        if not tradebook.empty:
            st.download_button("Rebalances CSV", tradebook.to_csv(index=False).encode(),
                               f"portfolio_rebalances_{ny_now():%Y%m%d}.csv", "text/csv",
                               key="dl_port_rebalance_csv_v3")
        if not monthly_grid.empty:
            st.download_button("Monthly returns CSV", monthly_grid.to_csv(index=False).encode(),
                               f"portfolio_monthly_{ny_now():%Y%m%d}.csv", "text/csv",
                               key="dl_port_monthly_csv_v4")

    # The as-of line and the source ages, as Actions and Backtest end with.
    render_data_quality_footer(
        total_stocks=len(rank_df),
        gap_count=gap_count(rank_df),
        short_count=int((rank_df.get("Short History", pd.Series()) == "Yes").sum()),
    )
