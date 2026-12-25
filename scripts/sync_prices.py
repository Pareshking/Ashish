"""Nightly US price sync from Yahoo (yfinance) into the committed store.

  python scripts/sync_prices.py --backfill      # every member from START
  python scripts/sync_prices.py                 # nightly: the recent sessions

The nightly run is idempotent and safe to start twice (the workflow does, to
cover daylight saving and GitHub's late starts): it asks only for sessions the
NYSE calendar says have settled (``market_time.last_downloadable_session``),
writes a file only when its content changed, and exits 0 with "up to date" when
there is nothing new.

What it refuses to write:
  * a session that is not an NYSE session, or has not settled yet;
  * a new session that fewer than MIN_COVERAGE of the universe have reached
    (Yahoo publishing late, or blocking us), after Nasdaq.com has been asked
    for the missing closes -- the next run tries again;
  * a symbol whose recent history disagrees with what is stored: its whole
    history is fetched again and replaced everywhere (Yahoo restates
    split-adjusted prices), but only by one that reaches as far back as ours;
  * a row that repeats an earlier session's (Yahoo after a buyout).

A stock that has just left the index is still fetched for LEFT_DAYS: the model
can hold it to the next month-end.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.core import market_time as mt  # noqa: E402
from src.loaders import nasdaq  # noqa: E402
from src.loaders import price_store as ps  # noqa: E402

START = "2008-01-01"
CHUNK = 150
RETRIES = 4
MIN_COVERAGE = 0.97
OVERLAP_SESSIONS = 10
GAP_DAYS = 120
LEFT_DAYS = 45
KEEP_SHARE = 0.98              # of a symbol's stored sessions, in a refetched history
NASDAQ_PROBE = 10
NASDAQ_THREADS = 4
RESTATE_TOLERANCE = 0.002      # 0.2% median disagreement on the overlap
UNIVERSE_FILE = os.path.join(ROOT, "data", "universe.csv")
MEMBERSHIP_FILE = os.path.join(ROOT, "data", "membership_history.csv")
# Splits Yahoo recorded without adjusting the earlier closes. A row stays, and
# the price audit fails on it, until price_corrections.csv has the event or the
# symbol's whole history is replaced.
UNAPPLIED_FILE = os.path.join(ROOT, "data", "unapplied_splits.csv")
BENCHMARK_FILE = os.path.join(ROOT, "data", "benchmarks.csv")
# SPY: the S&P 500 benchmark (dividend-adjusted as SPY_TR); SPTM: the S&P 1500
# ETF (Yahoo's ^SP1500 has no history); the three S&P price indices.
BENCHMARKS = ["SPY", "SPTM", "^GSPC", "^SP400", "^SP600"]
# The S&P 400 and 600 with dividends: Yahoo's ^SP400TR and ^SP600TR have one value
# each (25 Dec 2026), so their ETFs, stored dividend-adjusted only (IJH_TR,
# IJR_TR), and the price index that stands in for a session an ETF lacks.
SIZE_FUNDS = {"IJH": "^SP400", "IJR": "^SP600"}
TOTAL_RETURN = ["SPTM", "SPY", *SIZE_FUNDS]
TR_NOISE = 0.0003              # Yahoo's adjusted closes differ by up to 0.0002 between two answers


def log(msg: str) -> None:
    print(msg, flush=True)


def universe() -> list[str]:
    return sorted(pd.read_csv(UNIVERSE_FILE)["Yahoo"].astype(str).unique())


def recent_leavers(syms: list[str], today) -> list[str]:
    """Symbols that left the S&P 1500 in the last LEFT_DAYS. MOS and ARE left
    on 23 Dec 2026 and still traded; their stored rows stopped on 21 Dec."""
    if not os.path.exists(MEMBERSHIP_FILE):
        return []
    h = pd.read_csv(MEMBERSHIP_FILE, dtype=str, keep_default_na=False)
    h = h[h["To"] != ""]
    since = str((pd.Timestamp(today) - pd.Timedelta(days=LEFT_DAYS)).date())
    left = h.loc[h["To"] >= since, "Symbol"].str.replace(".", "-", regex=False)
    return sorted(set(left) - set(syms))


def _download(tickers: list[str], start: str | None) -> pd.DataFrame:
    import yfinance as yf

    last = None
    for attempt in range(RETRIES):
        try:
            # No start means the whole history: yfinance's own default is one month.
            span = {"start": start} if start else {"period": "max"}
            df = yf.download(tickers, **span, interval="1d", auto_adjust=False,
                             actions=True, group_by="column", threads=True,
                             progress=False, timeout=60)
            if df is not None and not df.empty:
                return df
            last = "empty response"
        except Exception as exc:  # noqa: BLE001 - network faults are retried
            last = f"{type(exc).__name__}: {exc}"
        wait = 2 ** (attempt + 1)
        log(f"  download attempt {attempt + 1} failed ({last}); retry in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"Yahoo download failed after {RETRIES} attempts: {last}")


def to_long(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """yfinance's wide frame -> (prices long, actions long)."""
    if not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("expected yfinance column MultiIndex (field, ticker)")
    s = raw.stack(level=1, future_stack=True)
    s.index.names = ["Date", "Symbol"]
    s = s.reset_index()
    prices = s.dropna(subset=["Close"])[["Date", "Symbol", "High", "Low", "Close", "Volume"]]
    a = s.rename(columns={"Dividends": "Dividend", "Stock Splits": "Split"})
    for c in ("Dividend", "Split"):
        if c not in a:
            a[c] = 0.0
    a[["Dividend", "Split"]] = a[["Dividend", "Split"]].fillna(0.0)
    actions = a[(a["Dividend"] != 0) | (a["Split"] != 0)][ps.ACTION_COLS]
    return ps.normalise(prices), actions


def fetch(tickers: list[str], start: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every chunk of ``tickers``. A chunk of a few tickers that Yahoo answers
    empty (a delisted or unserved symbol) is reported and skipped; the run
    fails only when a large chunk is empty, which means Yahoo refused us."""
    px, ac = [], []
    for i in range(0, len(tickers), CHUNK):
        part = tickers[i:i + CHUNK]
        log(f"  fetching {i + 1}-{i + len(part)} of {len(tickers)} from {start}")
        try:
            raw = _download(part, start)
        except RuntimeError:
            if len(part) <= 10:
                log(f"::warning::Yahoo served nothing for {' '.join(part)}")
                continue
            raise
        p, a = to_long(raw)
        px.append(p)
        ac.append(a)
    if not px:
        return ps.normalise(None), pd.DataFrame(columns=ps.ACTION_COLS)
    return (ps.normalise(pd.concat(px, ignore_index=True)),
            pd.concat(ac, ignore_index=True) if ac else pd.DataFrame(columns=ps.ACTION_COLS))


LAST_LAG = 5


def _stale(stored: pd.DataFrame, sym: str, target) -> bool:
    """No stored row for ``sym`` in the last LAST_LAG sessions before ``target``."""
    rows = stored[stored["Symbol"] == sym]
    if rows.empty:
        return True
    recent = mt.recent_trading_days(LAST_LAG + 1, as_of=pd.Timestamp(target).date())
    return pd.Timestamp(rows["Date"].max()).date() < min(recent)


def settled_only(long: pd.DataFrame, target) -> pd.DataFrame:
    """Drop rows after the last settled session and rows on non-sessions."""
    if long.empty:
        return long
    keep = long["Date"] <= pd.Timestamp(target)
    sessions = {d for d in long["Date"].unique() if mt.is_session(pd.Timestamp(d).date())}
    return long[keep & long["Date"].isin(sessions)].reset_index(drop=True)


def drop_repeats(rows: pd.DataFrame, stored: pd.DataFrame, since) -> pd.DataFrame:
    """``rows`` without those from ``since`` on that repeat one of the symbol's
    three rows before: the same high, low and close, and volume within 0.1%.
    After AES was bought out (2 Dec 2026) Yahoo served 1 Dec's row again for 3
    and 4 Dec (15.05, 15.03, 15.04; 74,504,600 shares, then 74,496,917). Thinly
    traded rows are left alone: a few hundred shares can truly repeat."""
    if rows.empty:
        return rows
    a = pd.concat([stored[ps.COLUMNS], rows[ps.COLUMNS]], ignore_index=True)
    a = a.drop_duplicates(["Date", "Symbol"], keep="last").sort_values(["Symbol", "Date"], ignore_index=True)
    g = a.groupby("Symbol", observed=True)
    hit = pd.Series(False, index=a.index)
    for k in (1, 2, 3):
        same = (a["Volume"] >= 10_000) & ((a["Volume"] / g["Volume"].shift(k) - 1).abs() < 1e-3)
        for c in ps.PRICE_COLS:
            same &= a[c].eq(g[c].shift(k))
        hit |= same
    bad = set(zip(a.loc[hit, "Symbol"], a.loc[hit, "Date"]))
    drop = [d >= pd.Timestamp(since) and (s, d) in bad for s, d in zip(rows["Symbol"], rows["Date"])]
    if any(drop):
        log("repeated rows not stored: " + " ".join(
            f"{s} {d.date()}" for s, d in rows.loc[drop, ["Symbol", "Date"]].itertuples(index=False)))
    return rows[~np.array(drop, dtype=bool)].reset_index(drop=True)


def unapplied_splits(stored: pd.DataFrame, fresh: pd.DataFrame, actions: pd.DataFrame) -> list[str]:
    """Splits newer than the store whose earlier closes Yahoo still returns as
    they were before the event. Yahoo recorded International Paper's 1.118 for
    DS Smith on 7 Dec 2026 and never divided the earlier closes; the day's move
    alone cannot show that, because the true move can hide the split."""
    if stored.empty or fresh.empty or actions.empty:
        return []
    out = []
    last = stored.sort_values("Date").groupby("Symbol").tail(1).set_index("Symbol")
    for a in actions[(actions["Split"] > 0) & ((actions["Split"] - 1).abs() > 0.01)].itertuples():
        if a.Symbol not in last.index or pd.Timestamp(a.Date) <= last.at[a.Symbol, "Date"]:
            continue
        f = fresh[(fresh["Symbol"] == a.Symbol) & (fresh["Date"] == last.at[a.Symbol, "Date"])]
        if len(f) and abs(float(f["Close"].iloc[0]) / float(last.at[a.Symbol, "Close"]) - 1) < RESTATE_TOLERANCE:
            out.append(f"{a.Symbol} {a.Split:g} on {pd.Timestamp(a.Date).date()}")
    return sorted(out)


def restated(stored: pd.DataFrame, fresh: pd.DataFrame) -> list[str]:
    """Symbols whose closes on the common sessions disagree with what is stored:
    the median, or the first one alone. When Yahoo applies an event some days
    late, most of the overlap is after it and agrees; only the first sessions
    move, and storing just those would leave a false jump where they start."""
    if stored.empty or fresh.empty:
        return []
    m = stored.merge(fresh, on=["Date", "Symbol"], suffixes=("_s", "_f"))
    if m.empty:
        return []
    m["r"] = (m["Close_f"] / m["Close_s"] - 1.0).abs()
    g = m.sort_values("Date").groupby("Symbol")["r"]
    return sorted(set(g.median()[lambda x: x > RESTATE_TOLERANCE].index)
                  | set(g.first()[lambda x: x > RESTATE_TOLERANCE].index))


def rejoined(have: set[str], stored: pd.DataFrame, fresh: pd.DataFrame) -> list[str]:
    """Symbols with older rows in the store and none on ``fresh``'s sessions (one
    back in the index after a while): a split in between would not be seen, so
    their whole history is fetched."""
    common = stored[["Date", "Symbol"]].merge(fresh[["Date", "Symbol"]], on=["Date", "Symbol"])
    return sorted((set(fresh["Symbol"]) & have) - set(common["Symbol"]))


def reaches_back(full: pd.DataFrame, dates: pd.DataFrame) -> tuple[set[str], list[str]]:
    """(symbols whose fetched history may replace ours, those it would cut short).
    Yahoo keeps one row of a stock that was bought out (AES, DV, HZO, ITGR, OGN,
    PCRX, QRVO: checked 25 Dec 2026), and a reused ticker starts late; either
    would delete the history the backtest reads. ``dates``: Date and Symbol of
    every stored row of these symbols."""
    ours = dates[["Date", "Symbol"]].astype({"Symbol": str})
    n = ours.groupby("Symbol").size()
    both = ours.merge(full[["Date", "Symbol"]].astype({"Symbol": str}), on=["Date", "Symbol"]).groupby("Symbol").size()
    share = both.reindex(n.index).fillna(0) / n
    short = sorted(set(share[share < KEEP_SHARE].index))
    return set(full["Symbol"]) - set(short), short


def record_unapplied(found: list[str], replaced: set[str]) -> None:
    """Keep data/unapplied_splits.csv: add tonight's, drop replaced histories."""
    old = pd.read_csv(UNAPPLIED_FILE, dtype=str) if os.path.exists(UNAPPLIED_FILE) else pd.DataFrame(columns=["Symbol", "Date", "Split"])
    new = pd.DataFrame([(s, d, r) for s, r, _, d in (f.split() for f in found)], columns=["Symbol", "Date", "Split"])
    out = pd.concat([old, new], ignore_index=True).drop_duplicates(["Symbol", "Date"], keep="last")
    out = out[~out["Symbol"].isin(replaced)].sort_values(["Symbol", "Date"])
    if len(out) or len(old):
        ps.write_text(out.to_csv(index=False), UNAPPLIED_FILE)


def coverage_ok(new_rows: pd.DataFrame, n_universe: int) -> tuple[pd.DataFrame, list[str]]:
    """Keep only new sessions that enough of the universe has reached."""
    notes = []
    if new_rows.empty:
        return new_rows, notes
    counts = new_rows.groupby("Date")["Symbol"].nunique()
    good = counts[counts >= MIN_COVERAGE * n_universe].index
    for d, n in counts.items():
        if d not in good:
            notes.append(f"{pd.Timestamp(d).date()}: {n}/{n_universe} symbols, held back")
    return new_rows[new_rows["Date"].isin(good)], notes


def fill_from_nasdaq(new_rows: pd.DataFrame, stored: pd.DataFrame, syms: list[str], target, today) -> pd.DataFrame:
    """``target``'s rows Yahoo has not published yet, from Nasdaq.com.

    Yahoo had 4 of 1,502 closes for 22 Dec 2026 ten hours after the close, and
    the session was held back for a day. Nasdaq.com's settled closes equal
    Yahoo's (31 members, 21-23 Dec 2026: no difference; highs and lows within
    0.03%, volumes within 2.1%). The next night's overlap replaces these rows
    with Yahoo's.

    A symbol is filled only if Nasdaq.com's close for the session before equals
    the stored one: a split or spin-off on ``target`` would rebase its earlier
    closes, and only Yahoo's full history can restate ours."""
    have = set(new_rows.loc[new_rows["Date"] == pd.Timestamp(target), "Symbol"])
    want = [s for s in syms if s not in have and not _stale(stored, s, target)]
    last = stored[stored["Date"] < pd.Timestamp(target)].sort_values("Date").groupby("Symbol").tail(1).set_index("Symbol")
    last = last[last.index.isin(want)]

    def ask(sym: str):
        try:
            h = nasdaq.history(sym, str(pd.Timestamp(last.at[sym, "Date"]).date()), str(today))
        except nasdaq.NasdaqUnavailable:
            return None
        h = h.set_index("Date")
        prev, now = pd.Timestamp(last.at[sym, "Date"]), pd.Timestamp(target)
        if prev not in h.index or now not in h.index:
            return None
        if abs(h.at[prev, "Close"] / float(last.at[sym, "Close"]) - 1) > RESTATE_TOLERANCE:
            return None
        return h.loc[[now]].reset_index()

    # A few first: when Nasdaq.com is down or has not posted the session, do
    # not ask it 1,500 times.
    names = list(last.index)
    probe = [ask(s) for s in names[:NASDAQ_PROBE]]
    got = [r for r in probe if r is not None]
    if got:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(NASDAQ_THREADS) as pool:
            got += [r for r in pool.map(ask, names[NASDAQ_PROBE:]) if r is not None]
    log(f"{target}: Yahoo has {len(have)}/{len(syms)}; Nasdaq.com filled {len(got)} of {len(names)} missing")
    return pd.concat([new_rows, ps.normalise(pd.concat(got, ignore_index=True))], ignore_index=True) if got else new_rows


def gap_start(stored: pd.DataFrame, target) -> dict[str, pd.Timestamp]:
    """Symbols with a session missing between their first and last stored rows
    in the last GAP_DAYS, and the first such session. The nightly overlap is
    shorter than some of Yahoo's outages (OLN, 9 sessions in Nov 2026), so
    these are asked for again from the hole."""
    recent = stored[stored["Date"] >= pd.Timestamp(target) - pd.Timedelta(days=GAP_DAYS)]
    if recent.empty:
        return {}
    have = ps.wide(recent, "Close").notna()
    inside = have.cummax() & have[::-1].cummax()[::-1] & ~have
    return {s: inside.index[inside[s]][0] for s in inside.columns[inside.any()]}


def merge_benchmarks(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """``new`` over the committed file, never losing a column or a session Yahoo
    left out tonight. A dividend-adjusted column (_TR) is restated as a whole at
    each dividend, so a stored session is put back by its return, not its level."""
    if old.empty:
        return new
    out = {}
    for c in dict.fromkeys([*new.columns, *old.columns]):
        n = new[c].dropna() if c in new else pd.Series(dtype=float)
        o = old[c].dropna() if c in old else pd.Series(dtype=float)
        if c.endswith("_TR"):
            same = o.index.intersection(n.index)
            if len(same) and (n[same] - o[same]).abs().max() <= TR_NOISE:
                n = o.combine_first(n)
            elif n.empty or len(o) and o.index[0] < n.index[0]:
                n = o
            for d in o.index.difference(n.index):
                p = n.index[n.index < d][-1]
                n = pd.concat([n, pd.Series([round(n[p] * o[d] / o[p], 4)], index=[d])]).sort_index() if p in o.index else n
            out[c] = n
        else:
            out[c] = n.combine_first(o)
        if len(o) and not o.index.isin(n.index).all():
            log(f"::warning::benchmarks: Yahoo left out {int((~o.index.isin(n.index)).sum())} stored session(s) of {c}; kept")
    return pd.DataFrame(out)


def extend_size_funds(w: pd.DataFrame) -> pd.DataFrame:
    """IJH_TR and IJR_TR carried to the newest session by the move of the price
    index they follow. On 25 Dec 2026 Yahoo's ended on the 23rd while SPY had the
    24th. Off by any dividend that day; the next run takes Yahoo's own."""
    for fund, index in SIZE_FUNDS.items():
        c = f"{fund}_TR"
        if c not in w or index not in w or w[c].last_valid_index() is None:
            continue
        last = w[c].last_valid_index()
        later = w.loc[w.index > last, index].dropna()
        if later.empty or pd.isna(w.at[last, index]):
            continue
        w.loc[later.index, c] = (w.at[last, c] * later / w.at[last, index]).round(4)
        log(f"{c}: no close after {last.date()}; {', '.join(str(d.date()) for d in later.index)} from {index}'s move")
    return w


def read_benchmarks() -> pd.DataFrame:
    if not os.path.exists(BENCHMARK_FILE):
        return pd.DataFrame()
    return pd.read_csv(BENCHMARK_FILE, index_col=0, parse_dates=True)


def sync_benchmarks(target) -> None:
    """Failure here is a warning: the prices are already written and must still
    be committed. The next run asks again (``benchmarks_current``)."""
    try:
        raw = _download([*BENCHMARKS, *SIZE_FUNDS], START)
        w = ps.wide(settled_only(to_long(raw)[0], target), "Close").drop(columns=list(SIZE_FUNDS), errors="ignore")
        w = w.round(4).astype(str).astype(float)    # float32 7378.44 is 7378.43994 as a float64
        adj = raw["Adj Close"]             # with dividends, for the ETFs
        adj.index = pd.to_datetime(adj.index).tz_localize(None)
        for s in TOTAL_RETURN:
            w[f"{s}_TR"] = adj[s].reindex(w.index)
        w = merge_benchmarks(read_benchmarks(), w.round(4)).sort_index().rename_axis("Date")
        w = extend_size_funds(w)
    except Exception as exc:  # noqa: BLE001 - Yahoo's faults come in many types
        log(f"::warning::benchmarks not refreshed ({type(exc).__name__}: {exc}); the committed file stands")
        return
    if ps.write_text(w.to_csv(date_format="%Y-%m-%d"), BENCHMARK_FILE):
        log(f"benchmarks written to {w.index.max().date()}")


def benchmarks_current(target) -> bool:
    b = read_benchmarks()
    return len(b) > 0 and all(b[c].last_valid_index() >= pd.Timestamp(target) for c in b.columns)


def missing_sessions(stored: pd.DataFrame, first, target, n_universe: int) -> list[pd.Timestamp]:
    """Sessions from ``first`` to ``target`` the store does not hold for most of
    the universe: the new ones, and any held back on an earlier night."""
    n = stored.groupby("Date")["Symbol"].nunique()
    days = [pd.Timestamp(d) for d in pd.bdate_range(first, target) if mt.is_session(d.date())]
    return [d for d in days if n.get(d, 0) < 0.5 * n_universe]


def run(backfill: bool = False, now=None) -> int:
    target = mt.last_downloadable_session(now=now)
    if target is None:
        log("no settled session in the lookback window; nothing to do")
        return 0
    syms = universe()
    today = mt.ny_today() if now is None else now.astimezone(mt.NY_TZ).date()
    if backfill:
        prices, actions = fetch(syms, START)
        prices = settled_only(prices, target)
        written = ps.store(prices, today)
        ps.write_actions(actions)
        log(f"backfill: {prices['Symbol'].nunique()} symbols, {len(prices):,} rows, {len(written)} files")
        missing = sorted(set(syms) - set(prices["Symbol"]))
        if missing:
            log(f"no Yahoo history for {len(missing)}: {' '.join(missing[:30])}")
    else:
        if update(syms, target, today) == "up to date":
            if not benchmarks_current(target):
                sync_benchmarks(target)
            return 0

    rolled = ps.roll_up(today)
    if rolled:
        log(f"rolled up {len(rolled) // 2} closed period file(s)")
    sync_benchmarks(target)
    return 0


def update(syms: list[str], target, today) -> str:
    """The nightly update of the price store. "up to date" when nothing is asked."""
    stored = ps.read_long(start=str(pd.Timestamp(target) - pd.Timedelta(days=GAP_DAYS)), corrected=False)
    latest = pd.Timestamp(stored["Date"].max()) if len(stored) else pd.Timestamp(START)
    start = pd.Timestamp(target) - pd.tseries.offsets.BDay(OVERLAP_SESSIONS + 5)
    # After an outage longer than the overlap, from before the last stored session.
    start = min(start, latest - pd.tseries.offsets.BDay(5))
    wanted = missing_sessions(stored, start, target, len(syms))

    # Members with no row for LAST_LAG sessions (acquired or delisted while still
    # listed, or never served by Yahoo) cannot make the store current and must
    # not make every run ask again.
    live = {s for s in syms if not _stale(stored, s, target)}
    if not wanted and live <= set(stored.loc[stored["Date"] == pd.Timestamp(target), "Symbol"]):
        log(f"up to date: store holds {latest.date()}, last settled session {target}"
            f" ({len(set(syms) - live)} member(s) without recent prices not counted)")
        return "up to date"

    # "Never stored" is judged on the whole store, not on this year's files: a
    # bought-out member still on Wikipedia's list has no row in the new year, and
    # asking for its full history again gets one row (reaches_back).
    have = set(ps.read_columns([])["Symbol"].astype(str).unique())
    new_syms = sorted(set(syms) - have)
    old_syms = sorted((set(syms) | set(recent_leavers(syms, today))) & have)
    start = str(start.date())
    none = pd.DataFrame(columns=ps.ACTION_COLS)
    fresh, fresh_actions = fetch(old_syms, start) if old_syms else (ps.normalise(None), none)
    fresh = settled_only(fresh, target)

    holes = {s: d for s, d in gap_start(stored, target).items() if s in set(old_syms)}
    if holes:
        log(f"asking again for missing sessions: {' '.join(sorted(holes))}")
        h, h_actions = fetch(sorted(holes), str(min(holes.values()).date()))
        fresh = ps.normalise(pd.concat([fresh, settled_only(h, target)], ignore_index=True))
        fresh_actions = pd.concat([fresh_actions, h_actions], ignore_index=True)
    fresh = drop_repeats(fresh, stored, start)

    split_left = unapplied_splits(stored, fresh, fresh_actions)
    for s in split_left:
        log(f"::warning::split recorded but earlier closes not adjusted: {s}; needs a row in data/price_corrections.csv")
    redo = sorted(set(restated(stored, fresh)) | set(rejoined(have, stored, fresh)))
    if redo:
        log(f"restated by Yahoo (refetching whole history): {' '.join(redo)}")
    full_syms = sorted(set(new_syms) | set(redo))
    full, full_actions = fetch(full_syms, START) if full_syms else (ps.normalise(None), none)
    full = drop_repeats(settled_only(full, target), stored, start)
    accepted, short = reaches_back(full, ps.read_columns([], symbols=redo)) if redo else (set(full["Symbol"]), [])
    if short:
        log(f"::warning::a refetched history is shorter than ours and was not used: {' '.join(short)}; "
            "a buyout, a reused ticker (data/reused_tickers.csv) or a short answer from Yahoo")
    full = full[full["Symbol"].isin(accepted)]
    # A restated symbol whose history was not replaced gets no rows tonight:
    # they would be on another basis than the stored ones.
    fresh = fresh[~fresh["Symbol"].isin(redo)]

    # A missing session is stored only once most of the universe has reached it,
    # counting every row there would be, refetched histories included.
    members = set(syms)
    asked = sorted((set(old_syms) - set(redo)) & members)
    for day in wanted[-3:]:
        n = pd.concat([x.loc[x["Date"] == day, "Symbol"] for x in (fresh, full)])
        if len(set(n) & members) < MIN_COVERAGE * len(syms):
            fresh = fill_from_nasdaq(fresh, stored, asked, day.date(), today)
    both = pd.concat([fresh, full], ignore_index=True)
    _, notes = coverage_ok(both[both["Date"].isin(wanted) & both["Symbol"].isin(members)], len(syms))
    for n in notes:
        log(n)
    reached = both[both["Symbol"].isin(members)].groupby("Date")["Symbol"].nunique()
    held = [d for d in wanted if reached.get(d, 0) < MIN_COVERAGE * len(syms)]
    fresh, full = fresh[~fresh["Date"].isin(held)], full[~full["Date"].isin(held)]

    written = ps.store(fresh, today)
    for sym in sorted(accepted):
        written += ps.replace_symbol(sym, full[full["Symbol"] == sym], today)
    # A replaced symbol's actions come only from its fresh full history; one Yahoo
    # did not serve keeps what is stored.
    actions_all = ps.read_actions(corrected=False)
    ps.write_actions(pd.concat([actions_all[~actions_all["Symbol"].isin(accepted)],
                                fresh_actions[~fresh_actions["Symbol"].isin(full_syms)],
                                full_actions[full_actions["Symbol"].isin(accepted)]], ignore_index=True))
    record_unapplied([s for s in split_left if s.split()[0] not in accepted], accepted)
    log(f"update to {target}: {len(set(written))} files written; new symbols {len(new_syms)}, "
        f"restated {len(set(redo) & accepted)}")
    if held:
        # A held-back session is not a failure of this run, but it must be seen;
        # the price audit fails once the store is two sessions behind.
        log("::warning::" + ("; ".join(notes) or "no rows for " + ", ".join(str(d.date()) for d in held)))
    return "updated"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args(argv)
    np.seterr(all="ignore")
    return run(backfill=args.backfill)


if __name__ == "__main__":
    raise SystemExit(main())
