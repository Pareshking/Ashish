"""The committed US price store.

Layout under ``data/prices/`` (git is the store; owner, 10 Nov 2026):

  YYYY.parquet          closed years
  YYYY-MM.parquet       closed months of the current year
  daily/YYYY-MM-DD.parquet  each session of the current month
  symbols/SYM.parquet   a symbol whose history was restated: all of it, up to that night
  actions.csv           Date, Symbol, Dividend, Split (from Yahoo)

Rows are long: Date, Symbol, High, Low, Close, Volume. Close/High/Low are
Yahoo's SPLIT-adjusted prices. Dividend adjustment is computed on load from
``actions.csv`` (``adjusted_close``) rather than stored, because Yahoo's
dividend-adjusted close restates every earlier row on every ex-date: storing it
would rewrite every year's file several times a week. A split also restates the
history. Rewriting it in every year's file cost git 90 MB an event (eight between
19 Nov and 23 Dec 2026), so a restated symbol gets a file of its own, about 0.1 MB:
up to that file's last session it alone counts, and the symbol's rows in the shared
files are ignored (they stay there, unread). Later sessions come from the shared files.
Read prices only through this module: a file of ``data/prices`` read directly can hold
such superseded rows.

``data/price_corrections.csv`` (evidence with each row) mends events Yahoo left
out. The stored files stay as Yahoo gave them; ``read_long`` and ``read_wide``
apply the corrections on the way out. ``data/action_corrections.csv`` does the
same for wrong dividend and split records, on ``read_actions``, and
``data/close_corrections.csv`` for one session's bad print.

Open is not stored: nothing in the strategy reads it (Paresh's sources were
close-only, and the charts draw closes).
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PRICES_DIR = os.path.join(ROOT, "data", "prices")
DAILY_DIR = os.path.join(PRICES_DIR, "daily")
ACTIONS_FILE = os.path.join(PRICES_DIR, "actions.csv")
CORRECTIONS_FILE = os.path.join(ROOT, "data", "price_corrections.csv")
ACTION_CORRECTIONS_FILE = os.path.join(ROOT, "data", "action_corrections.csv")
CLOSE_CORRECTIONS_FILE = os.path.join(ROOT, "data", "close_corrections.csv")
CORRECTION_TOLERANCE = 0.005

PRICE_COLS = ["High", "Low", "Close"]
COLUMNS = ["Date", "Symbol", *PRICE_COLS, "Volume"]
ACTION_COLS = ["Date", "Symbol", "Dividend", "Split"]

_YEAR = re.compile(r"^(\d{4})\.parquet$")
_MONTH = re.compile(r"^(\d{4})-(\d{2})\.parquet$")
_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\.parquet$")


# ── shape ────────────────────────────────────────────────────────────────────
def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Canonical dtypes and order, so two writes of the same data are the same
    bytes and a rerun of the sync commits nothing."""
    if df is None or df.empty:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             zip(COLUMNS, ["datetime64[ns]", "str", "float32", "float32", "float32", "int64"])})
    out = df[COLUMNS].copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).astype("datetime64[ns]").dt.normalize()
    out["Symbol"] = out["Symbol"].astype(str)
    for c in PRICE_COLS:
        out[c] = out[c].astype("float32")
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0).astype("int64")
    out = out.dropna(subset=["Close"])
    out = out.drop_duplicates(["Date", "Symbol"], keep="last")
    return out.sort_values(["Date", "Symbol"]).reset_index(drop=True)


def write(df: pd.DataFrame, path: str) -> bool:
    """Write ``df`` to ``path`` only if the content changed. Returns True if written."""
    df = normalise(df)
    if os.path.exists(path):
        try:
            if normalise(pd.read_parquet(path)).equals(df):
                return False
        except Exception:  # noqa: BLE001 - an unreadable file is rewritten
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=9)
    os.replace(tmp, path)
    return True


def write_text(text: str, path: str) -> bool:
    """Write ``text`` only if it changed, whole or not at all: the nightly job
    commits ``data/`` even after some steps fail. Returns True if written."""
    if os.path.exists(path):
        with open(path) as fh:
            if fh.read() == text:
                return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return True


# ── files ────────────────────────────────────────────────────────────────────
def files(prices_dir: str = PRICES_DIR) -> dict[str, list[str]]:
    years, months, days = [], [], []
    for p in sorted(glob.glob(os.path.join(prices_dir, "*.parquet"))):
        n = os.path.basename(p)
        if _YEAR.match(n):
            years.append(p)
        elif _MONTH.match(n):
            months.append(p)
    for p in sorted(glob.glob(os.path.join(prices_dir, "daily", "*.parquet"))):
        if _DAY.match(os.path.basename(p)):
            days.append(p)
    return {"years": years, "months": months, "days": days}


def symbol_path(symbol: str, prices_dir: str = PRICES_DIR) -> str:
    return os.path.join(prices_dir, "symbols", f"{symbol}.parquet")


def symbol_files(prices_dir: str = PRICES_DIR) -> dict[str, str]:
    """The symbols with a file of their own, and its path."""
    return {os.path.basename(p)[:-len(".parquet")]: p
            for p in sorted(glob.glob(os.path.join(prices_dir, "symbols", "*.parquet")))}


def _own(prices_dir: str, columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Every row of the symbols' own files, and each such symbol's last session there."""
    paths = symbol_files(prices_dir)
    if not paths:
        return normalise(None)[columns or COLUMNS], pd.Series(dtype="datetime64[ns]")
    rows = pd.concat([pd.read_parquet(p, columns=columns) for p in paths.values()], ignore_index=True)
    return rows, rows.groupby("Symbol")["Date"].max()


def _shared_only(df: pd.DataFrame, until: pd.Series) -> pd.DataFrame:
    """``df`` without the rows a symbol's own file supersedes."""
    if until.empty:
        return df
    return df[~(df["Date"] <= df["Symbol"].astype(str).map(until))]


def file_for(day: pd.Timestamp, today: pd.Timestamp, prices_dir: str = PRICES_DIR) -> str:
    """Where a session's rows belong, given which periods are closed by ``today``."""
    day, today = pd.Timestamp(day), pd.Timestamp(today)
    if day.year < today.year:
        return os.path.join(prices_dir, f"{day.year}.parquet")
    if (day.year, day.month) < (today.year, today.month):
        return os.path.join(prices_dir, f"{day:%Y-%m}.parquet")
    return os.path.join(prices_dir, "daily", f"{day:%Y-%m-%d}.parquet")


def read_corrections(path: str = CORRECTIONS_FILE) -> pd.DataFrame:
    """Events Yahoo left out of its price history, each with its evidence.
    Columns: Symbol, ExDate, PrevDate, YahooMove (close on ExDate over close on
    PrevDate, as Yahoo has it), Factor (for every price before ExDate), ..."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=["Symbol", "ExDate", "PrevDate", "YahooMove", "Factor"])
    return pd.read_csv(path, parse_dates=["ExDate", "PrevDate"], dtype={"Symbol": str})


def _path_holding(day: pd.Timestamp, prices_dir: str) -> str | None:
    for p in (os.path.join(prices_dir, "daily", f"{day:%Y-%m-%d}.parquet"),
              os.path.join(prices_dir, f"{day:%Y-%m}.parquet"), os.path.join(prices_dir, f"{day:%Y}.parquet")):
        if os.path.exists(p):
            return p
    return None


def _stored_closes(keys: set[tuple[str, pd.Timestamp]], prices_dir: str) -> dict[tuple, float]:
    """The closes as stored for (symbol, session) pairs; each file opened once."""
    want: dict[str, set] = {}
    _, until = _own(prices_dir, ["Date", "Symbol", "Close"])
    for key in keys:
        p = _path_holding(key[1], prices_dir)
        if key[0] in until.index and key[1] <= until[key[0]]:
            p = symbol_path(key[0], prices_dir)
        if p is not None:
            want.setdefault(p, set()).add(key)
    got: dict[tuple, float] = {}
    for p, part in want.items():
        df = pd.read_parquet(p, columns=["Date", "Symbol", "Close"],
                             filters=[("Symbol", "in", {s for s, _ in part}), ("Date", "in", {d for _, d in part})])
        got.update({(s, d): float(v) for s, d, v in zip(df["Symbol"], df["Date"], df["Close"])})
    return got


def read_close_corrections(path: str = CLOSE_CORRECTIONS_FILE) -> pd.DataFrame:
    """Single sessions Yahoo has wrong (a bad print, or a placeholder at the
    price before), each with its evidence. Columns: Symbol, Date, PrevDate (a
    session that is right), StoredMove (close on Date over close on PrevDate as
    stored), PrevClose, Close, High, Low (the second source's, on its own share
    basis), ..."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=["Symbol", "Date", "PrevDate", "StoredMove", "PrevClose", "Close", "High", "Low"])
    return pd.read_csv(path, parse_dates=["Date", "PrevDate"], dtype={"Symbol": str})


def close_fixes(prices_dir: str = PRICES_DIR, corrections: pd.DataFrame | None = None) -> pd.DataFrame:
    """The single sessions to replace: Symbol, Date, High, Low, Close on the
    store's own basis (the stored close of PrevDate times the second source's
    move). As with active_corrections, a row counts only while the stored move
    is the wrong one it was written for."""
    c = read_close_corrections() if corrections is None else corrections
    got = _stored_closes({(r.Symbol, d) for r in c.itertuples() for d in (r.PrevDate, r.Date)}, prices_dir)
    out = []
    for r in c.itertuples():
        prev, now = got.get((r.Symbol, r.PrevDate)), got.get((r.Symbol, r.Date))
        if prev and now and abs(now / prev / r.StoredMove - 1) < CORRECTION_TOLERANCE:
            k = prev / r.PrevClose
            out.append((r.Symbol, r.Date, r.High * k, r.Low * k, r.Close * k))
    return pd.DataFrame(out, columns=["Symbol", "Date", *PRICE_COLS])


def active_corrections(prices_dir: str = PRICES_DIR, corrections: pd.DataFrame | None = None) -> pd.DataFrame:
    """The corrections the stored history still needs. One is applied only while
    the stored move over its two sessions is the uncorrected one it was written
    for: once Yahoo repairs its history the correction drops out by itself
    instead of being applied on top. (The move, not the price: a later split
    rescales both sessions alike.)"""
    c = read_corrections() if corrections is None else corrections
    got = _stored_closes({(r.Symbol, day) for r in c.itertuples() for day in (r.PrevDate, r.ExDate)}, prices_dir)
    keep = []
    for r in c.itertuples():
        prev, ex = got.get((r.Symbol, r.PrevDate)), got.get((r.Symbol, r.ExDate))
        keep.append(bool(prev and ex) and abs(ex / prev / r.YahooMove - 1) < CORRECTION_TOLERANCE)
    return c[pd.Series(keep, index=c.index, dtype=bool)]


def read_long(prices_dir: str = PRICES_DIR, start: str | None = None, corrected: bool = True) -> pd.DataFrame:
    """Every stored row from ``start``'s year. ``corrected=False`` is Yahoo's
    history as stored: what the sync compares a fresh download with."""
    f = files(prices_dir)
    paths = f["years"] + f["months"] + f["days"]
    if start:
        y0 = pd.Timestamp(start).year
        paths = [p for p in paths if int(os.path.basename(p)[:4]) >= y0]
    if not paths:
        return normalise(None)
    own, until = _own(prices_dir)
    if start:
        own = own[own["Date"].dt.year >= y0]
    out = normalise(pd.concat([*(_shared_only(pd.read_parquet(p), until) for p in paths), own], ignore_index=True))
    if not corrected:
        return out
    for r in close_fixes(prices_dir).itertuples():
        m = (out["Symbol"] == r.Symbol) & (out["Date"] == r.Date)
        out.loc[m, PRICE_COLS] = np.array([r.High, r.Low, r.Close], dtype="float32")
    for r in active_corrections(prices_dir).itertuples():
        m = (out["Symbol"] == r.Symbol) & (out["Date"] < r.ExDate)
        out.loc[m, PRICE_COLS] = (out.loc[m, PRICE_COLS].astype("float64") * r.Factor).astype("float32")
        # Price times volume stays the value that traded.
        out.loc[m, "Volume"] = (out.loc[m, "Volume"] / r.Factor).round().astype("int64")
    return out


def read_columns(columns: list[str], prices_dir: str = PRICES_DIR, start: str | None = None,
                 symbols=None) -> pd.DataFrame:
    """A light read for the app: only ``columns`` (plus Date, Symbol), rows from
    ``start``, only ``symbols``; no re-sorting or dtype normalisation, which on
    the whole store doubles the peak memory of a cold start."""
    f = files(prices_dir)
    paths = f["years"] + f["months"] + f["days"]
    if start:
        y0 = pd.Timestamp(start).year
        paths = [p for p in paths if int(os.path.basename(p)[:4]) >= y0]
    cols = ["Date", "Symbol", *[c for c in columns if c not in ("Date", "Symbol")]]
    keep = set(symbols) if symbols is not None else None
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tables = []
    _, until = _own(prices_dir, ["Date", "Symbol"])
    own_syms = pa.array(until.index.astype(str), type=pa.string())
    mine = set(symbol_files(prices_dir).values())
    for p in [*paths, *sorted(mine)]:
        # Symbol as a dictionary column: six million short strings as Python
        # objects were most of a cold start's peak memory.
        t = pq.read_table(p, columns=cols, read_dictionary=["Symbol"])
        if len(until) and p not in mine:
            at = pc.index_in(pc.cast(t["Symbol"], pa.string()), value_set=own_syms)
            last = pc.take(pa.array(until.to_numpy(), type=t.schema.field("Date").type), at)
            t = t.filter(pc.fill_null(pc.greater(t["Date"], last), True))
        if start:
            t = t.filter(pc.greater_equal(t["Date"], pa.scalar(pd.Timestamp(start), type=t.schema.field("Date").type)))
        if keep is not None:
            t = t.filter(pc.is_in(pc.cast(t["Symbol"], pa.string()), value_set=pa.array(sorted(keep))))
        tables.append(t)
    if not tables:
        return pd.DataFrame(columns=cols)
    return pa.concat_tables(tables).unify_dictionaries().combine_chunks().to_pandas()


def read_wide(columns: list[str], prices_dir: str = PRICES_DIR, start: str | None = None,
              symbols=None, dtype: str = "float64") -> dict[str, pd.DataFrame]:
    """Wide frames (Date x Symbol) for each of ``columns``, pivoted one partition
    file at a time so the six-million-row long table never exists at once (on
    the whole store that table was 400 MB of a cold start's peak)."""
    f = files(prices_dir)
    paths = f["years"] + f["months"] + f["days"]
    if start:
        y0 = pd.Timestamp(start).year
        paths = [p for p in paths if int(os.path.basename(p)[:4]) >= y0]
    keep = list(dict.fromkeys(symbols)) if symbols is not None else None
    pieces: dict[str, list[pd.DataFrame]] = {c: [] for c in columns}
    for p in paths:
        df = pd.read_parquet(p, columns=["Date", "Symbol", *columns])
        if start:
            df = df[df["Date"] >= pd.Timestamp(start)]
        if keep is not None:
            df = df[df["Symbol"].isin(set(keep))]
        for c in columns:
            pieces[c].append(df.pivot(index="Date", columns="Symbol", values=c))
        del df
    own, until = _own(prices_dir, ["Date", "Symbol", *columns])
    if start:
        own = own[own["Date"] >= pd.Timestamp(start)]
    if keep is not None:
        own = own[own["Symbol"].isin(set(keep))]
    out = {}
    fixes = [r for r in active_corrections(prices_dir).itertuples() if keep is None or r.Symbol in set(keep)]
    prints = [r for r in close_fixes(prices_dir).itertuples() if keep is None or r.Symbol in set(keep)]
    for c in columns:
        if not pieces[c]:
            out[c] = pd.DataFrame()
            continue
        w = pd.concat(pieces[c], axis=0, sort=False)
        pieces[c] = []
        w = w[~w.index.duplicated(keep="last")].sort_index().astype(dtype)
        if len(own):
            mine = own.pivot(index="Date", columns="Symbol", values=c).astype(dtype)
            w = w.reindex(index=w.index.union(mine.index), columns=[*w.columns, *mine.columns.difference(w.columns)])
            for s in mine.columns:
                w.loc[w.index <= until[s], s] = np.nan
                w.loc[mine.index[mine[s].notna()], s] = mine[s].dropna()
        if keep is not None:
            w = w.reindex(columns=[s for s in keep if s in w.columns])
        w.index.name = "Date"
        w.columns.name = None
        for r in prints if c in PRICE_COLS else ():
            if r.Symbol in w.columns and r.Date in w.index:
                w.loc[r.Date, r.Symbol] = getattr(r, c)
        for r in fixes:
            if r.Symbol in w.columns:
                before = w.index < r.ExDate
                w.loc[before, r.Symbol] = w.loc[before, r.Symbol] * (r.Factor if c in PRICE_COLS else 1 / r.Factor)
        out[c] = w
    return out


def store(long: pd.DataFrame, today, prices_dir: str = PRICES_DIR) -> list[str]:
    """Write ``long`` into the partition files it belongs to, merged with what is
    there (new rows win). Returns the paths written."""
    long = normalise(long)
    if long.empty:
        return []
    written = []
    keys = long["Date"].map(lambda d: file_for(d, today, prices_dir))
    _, until = _own(prices_dir, ["Date", "Symbol"])
    own = long["Date"] <= long["Symbol"].map(until) if len(until) else pd.Series(False, index=long.index)
    keys = keys.mask(own, long["Symbol"].map(lambda s: symbol_path(s, prices_dir)))
    for path, part in long.groupby(keys, sort=True):
        old = pd.read_parquet(path) if os.path.exists(path) else None
        merged = part if old is None else pd.concat([normalise(old), part], ignore_index=True)
        if write(merged, path):
            written.append(path)
    return written


def replace_symbol(symbol: str, history: pd.DataFrame, today, prices_dir: str = PRICES_DIR) -> list[str]:
    """Replace every stored row of ``symbol`` with ``history`` (after a split
    restated it), in the symbol's own file. A shared file loses only rows later
    than ``history``'s last, which would otherwise count beside it."""
    history = normalise(history[history["Symbol"] == symbol])
    if history.empty:
        raise ValueError(f"no history to replace {symbol} with")
    end, written = history["Date"].max(), []
    f = files(prices_dir)
    for path in f["years"] + f["months"] + f["days"]:
        if os.path.basename(path)[:-len(".parquet")] < str(end.date())[:len(os.path.basename(path)) - len(".parquet")]:
            continue                     # a closed period before the history's last session
        df = normalise(pd.read_parquet(path))
        late = (df["Symbol"] == symbol) & (df["Date"] > end)
        if late.any() and write(df[~late], path):
            written.append(path)
    path = symbol_path(symbol, prices_dir)
    if write(history, path):
        written.append(path)
    return sorted(written)


def roll_up(today, prices_dir: str = PRICES_DIR) -> list[str]:
    """Merge closed days into their month and closed months into their year.
    Idempotent: a period is merged only once it is closed by ``today``."""
    today = pd.Timestamp(today)
    changed: list[str] = []
    f = files(prices_dir)
    for path in f["days"] + f["months"]:
        n = os.path.basename(path)
        y = int(n[:4])
        m = int(n[5:7])
        closed_month = (y, m) < (today.year, today.month)
        is_day = path in f["days"]
        if is_day and closed_month or (not is_day and y < today.year):
            target = file_for(pd.Timestamp(year=y, month=m, day=1), today, prices_dir)
            old = pd.read_parquet(target) if os.path.exists(target) else None
            part = pd.read_parquet(path)
            # The closed period's own file wins (the last row is kept): what it
            # already holds was written by tonight's sync, after ``path``.
            merged = part if old is None else pd.concat([part, old], ignore_index=True)
            write(merged, target)
            os.remove(path)
            changed += [target, path]
    return changed


# ── actions ──────────────────────────────────────────────────────────────────
def read_action_corrections(path: str = ACTION_CORRECTIONS_FILE) -> pd.DataFrame:
    """Dividend and split records Yahoo has wrong, each with its evidence.
    Columns: Symbol, Date, YahooDividend, YahooSplit (its record, 0 and 0 when
    it has none), Dividend, Split (what to use instead), ..."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=["Symbol", "Date", "YahooDividend", "YahooSplit", "Dividend", "Split"])
    return pd.read_csv(path, parse_dates=["Date"], dtype={"Symbol": str})


def read_actions(path: str | None = None, corrected: bool = True, prices_dir: str = PRICES_DIR) -> pd.DataFrame:
    """Dividends and splits. ``corrected=False`` is Yahoo's record as stored:
    what the syncs rewrite. Corrected, a wrong record is replaced while it is
    still the one the correction was written for, and dividends paid before a
    corrected price event are scaled with the prices they were paid on."""
    path = path or os.path.join(prices_dir, "actions.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=ACTION_COLS)
    a = pd.read_csv(path, parse_dates=["Date"])[ACTION_COLS]
    if not corrected:
        return a
    for r in read_action_corrections().itertuples():
        m = (a["Symbol"] == r.Symbol) & (a["Date"] == r.Date)
        had = a.loc[m, ["Dividend", "Split"]].sum()
        if abs(had["Dividend"] - r.YahooDividend) > 1e-4 or abs(had["Split"] - r.YahooSplit) > 1e-4:
            continue
        a = a[~m]
        if r.Dividend or r.Split:
            a = pd.concat([a, pd.DataFrame([[r.Date, r.Symbol, float(r.Dividend), float(r.Split)]],
                                           columns=ACTION_COLS)], ignore_index=True)
    for r in active_corrections(prices_dir).itertuples():
        a.loc[(a["Symbol"] == r.Symbol) & (a["Date"] < r.ExDate), "Dividend"] *= r.Factor
    return a.sort_values(["Symbol", "Date"], ignore_index=True)


def write_actions(actions: pd.DataFrame, path: str = ACTIONS_FILE) -> bool:
    a = actions[ACTION_COLS].copy()
    a["Date"] = pd.to_datetime(a["Date"]).dt.tz_localize(None).dt.normalize()
    a["Dividend"] = a["Dividend"].astype(float).round(6)
    a["Split"] = a["Split"].astype(float).round(6)
    a = a[(a["Dividend"] != 0) | (a["Split"] != 0)]
    a = a.drop_duplicates(["Date", "Symbol"], keep="last").sort_values(["Symbol", "Date"])
    return write_text(a.to_csv(index=False, date_format="%Y-%m-%d"), path)


# ── wide frames for the engine ───────────────────────────────────────────────
def wide(long: pd.DataFrame, column: str) -> pd.DataFrame:
    if isinstance(long["Symbol"].dtype, pd.CategoricalDtype):
        # A pivot on a categorical builds every category, observed or not, and
        # unstack keeps them; one code per row is far lighter than a string.
        sym = long["Symbol"].cat.remove_unused_categories()
        dates, d_codes = pd.factorize(long["Date"], sort=True)
        import numpy as np

        arr = np.full((len(d_codes), len(sym.cat.categories)), np.nan, dtype="float64")
        arr[dates, sym.cat.codes.to_numpy()] = long[column].to_numpy(dtype="float64")
        w = pd.DataFrame(arr, index=pd.DatetimeIndex(d_codes, name="Date"), columns=list(sym.cat.categories))
        w.columns.name = None
        return w.sort_index()
    w = long.pivot(index="Date", columns="Symbol", values=column)
    w.index.name = "Date"
    w.columns.name = None
    return w.sort_index()


def is_clean_ratio(ratio: float) -> bool:
    """A split ratio a board would declare (2, 3/2, 1/10 ...). Yahoo writes a
    spin-off as a split by the price drop (DHR 1.319 for Fortive, 5 Jul 2016)."""
    if not np.isfinite(ratio) or ratio <= 0:
        return False
    return any(abs(r * k - round(r * k)) < 1e-3 and 1 <= round(r * k) <= 100
               for r in (ratio, 1.0 / ratio) for k in range(1, 11))


def spin_dividends(actions: pd.DataFrame) -> pd.Series:
    """Rows whose dividend is a spin-off Yahoo has ALSO written as a split on the
    same day: a dividend at least SPIN_YIELD of the price beside a split whose
    ratio no board would declare. The split already keeps the series continuous,
    so applying the dividend too books the spin-off twice (DHR +61% on 5 Jul 2016
    while the close moved +3.6%; checked against the CRSP-checked dataset
    Johnbrick123/sp500-data, 10 Nov 2026). Returns a boolean mask on ``actions``;
    the yield test is applied in adjusted_close, where the price is known."""
    split = actions["Split"].fillna(0).astype("float64")
    odd = (split > 0) & ~split.map(is_clean_ratio)
    return odd & (actions["Dividend"].fillna(0) > 0)


SPIN_YIELD = 0.02


def adjusted_close(close: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Total-return close: split-adjusted close scaled back by every later
    dividend, by the CRSP and S&P convention: the ex-date return is
    (close + dividend) / previous close - 1, so the factor on the ex-date is
    close / (close + dividend).

    Yahoo's factor, 1 - dividend / previous close, agrees for an ordinary
    dividend but not for a large one: KDP's $103.75 special on 10 Jul 2018
    (close 123.66 -> 22.19) is +1.8% for the holder and +11.5% by Yahoo's
    factor. Changed 10 Nov 2026 (docs/DATA_CORRECTNESS.md).

    A dividend whose ex-date is not a row of ``close`` is applied at the next
    row; one on the first row (no previous close) is ignored, and so is a
    spin-off Yahoo also wrote as a split (spin_dividends).
    """
    close = close.astype("float64")
    if actions is None or actions.empty:
        return close.copy()
    acts = actions[actions["Symbol"].isin(close.columns)]
    spin = spin_dividends(acts) if "Split" in acts else pd.Series(False, index=acts.index)
    div = acts[acts["Dividend"] > 0]
    spin = spin.loc[div.index].to_numpy()
    idx = close.index
    pos = idx.searchsorted(pd.to_datetime(div["Date"]).values)
    col = close.columns.get_indexer(div["Symbol"])
    ok = (pos > 0) & (pos < len(idx))
    pos, col, spin = pos[ok], col[ok], spin[ok]
    amount = div["Dividend"].to_numpy(dtype="float64")[ok]
    filled = close.ffill().to_numpy()
    prev, now = filled[pos - 1, col], filled[pos, col]
    good = np.isfinite(prev) & (prev > 0) & np.isfinite(now) & (now > 0) & (amount < prev)
    good &= ~(spin & (amount >= SPIN_YIELD * prev))
    f = np.ones(close.shape, dtype="float64")
    # Two dividends landing on one row multiply (np.multiply.at is unbuffered).
    np.multiply.at(f, (pos[good], col[good]), now[good] / (now[good] + amount[good]))
    factors = pd.DataFrame(f, index=idx, columns=close.columns)
    # Each row is scaled by the product of the factors strictly AFTER it.
    after = factors[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return close * after
