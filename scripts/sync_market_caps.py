"""Market capitalisation for the S&P 1500.

Nasdaq.com's screener serves every US-listed stock's market cap and last sale
in one request. The share count is taken as marketCap / lastsale (both from the
same Nasdaq row) and valued at OUR latest stored close, so the cap is dated to
the same session as the ranking. A member Nasdaq leaves blank (Brown-Forman B,
10 Nov 2026) is asked of Yahoo (``fast_info``: shares outstanding).

When Nasdaq does not answer (it timed out on every nightly run from 17 to
24 Dec 2026; see src/loaders/nasdaq.py), or leaves out a member it had, the last
share counts are carried forward, multiplied by any split since, and valued at
the latest close; only members with no earlier count are asked of Yahoo. Yahoo does not stand in for the whole list: on 24 Dec 2026 it was more
than 10% away from Nasdaq on 27 of 1,402 members, mostly dual-class companies
(TKO, CVNA) where it counts one class.

Writes ``data/market_caps.csv``: Symbol, Shares, Close, MarketCap, AsOf (the
close's session), Source, SharesAsOf (the session the share count dates from).
Exit 1, after writing, once carried counts are older than MAX_CARRY_DAYS.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.loaders import nasdaq  # noqa: E402
from src.loaders import price_store as ps  # noqa: E402

OUT = os.path.join(ROOT, "data", "market_caps.csv")
UNIVERSE = os.path.join(ROOT, "data", "universe.csv")
MAX_CARRY_DAYS = 30            # buybacks and issues move a count slowly; a month is enough

SPLIT_DAYS = 120               # how long after a split Nasdaq's count is held against it


def nasdaq_shares() -> pd.Series:
    try:
        rows = nasdaq.get_json("screener/stocks", {"tableonly": "true", "download": "true"})["data"]["rows"]
    except (nasdaq.NasdaqUnavailable, KeyError, TypeError) as exc:
        print(f"Nasdaq screener: no answer ({exc})", flush=True)
        return pd.Series(dtype=float)
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows)
    df["Yahoo"] = df["symbol"].str.strip().str.upper().str.replace("/", "-", regex=False)
    cap = pd.to_numeric(df["marketCap"], errors="coerce")
    last = pd.to_numeric(df["lastsale"].str.replace(r"[$,]", "", regex=True), errors="coerce")
    shares = (cap / last).where((cap > 0) & (last > 0))
    return pd.Series(shares.values, index=df["Yahoo"]).dropna()


def yahoo_shares(symbols: list[str]) -> pd.Series:
    import yfinance as yf

    out = {}
    for s in symbols:
        try:
            v = yf.Ticker(s).fast_info.get("shares")
            if v:
                out[s] = float(v)
        except Exception:  # noqa: BLE001 - one missing cap is reported, not fatal
            pass
    return pd.Series(out, dtype=float)


def clean_splits(actions: pd.DataFrame) -> pd.DataFrame:
    return actions[(actions["Split"] > 0) & (actions["Split"] != 1) & actions["Split"].map(ps.is_clean_ratio)]


def _near(a: float, b: float, tol: float = 0.03) -> bool:
    return abs(a / b - 1) < tol


def after_split(shares: pd.Series, old: pd.Series, splits: pd.DataFrame) -> pd.Series:
    """Nasdaq's counts corrected around a split; only the symbols that change.

    Late: Yahoo restates the price the night before the split trades, Nasdaq's
    count follows a day later (SNDK, 19 Nov 2026: 142 million shares at the
    price of 1,138 million, $13bn for $107bn). The last count, restated, stands.
    Wrong: Nasdaq then had SNDK's 8-for-1 as nine shares for one, for good
    (1,280.6 million; 10-Q: 142,289,365 on 26 Oct 2026, times eight 1,138.3).
    Taken as such only when the ratio is that one exactly: against the last
    count restated, or against Yahoo's count once the wrong one is our own."""
    out = {}
    for sym, r in zip(splits["Symbol"], splits["Split"]):
        n, c = shares.get(sym), old.get(sym)
        if pd.isna(n) or n is None:
            continue
        known = c is not None and not pd.isna(c)
        if known and (_near(n * r, c) or _near(n * r, c * (r + 1), 0.005)):
            out[sym] = c
        elif r > 1 and known and _near(n, c, 0.005):
            y = yahoo_shares([sym]).get(sym)
            if y and _near(n * r, y * (r + 1), 0.002):
                out[sym] = n * r / (r + 1)
    return pd.Series(out, dtype=float)


def carried_shares(old: pd.DataFrame, actions: pd.DataFrame, closes: pd.DataFrame | None = None) -> pd.DataFrame:
    """The committed share counts (index Symbol: Shares, SharesAsOf), restated
    for splits after the file's close (AsOf, which every write moves on, so a
    split is applied once however many nights the count is carried). Yahoo writes
    a spin-off as a fractional split (IP 1.118, 7 Dec 2026); that leaves the
    count alone. A split known the night before it trades is dated after the
    close it is already applied to: when the store's close for the file's day
    (closes: Date, Symbol, Close) is the file's own, the count has it too."""
    out = old.dropna(subset=["Shares"]).set_index("Symbol")
    was = out
    dated = out["SharesAsOf"] if "SharesAsOf" in out else out["AsOf"]
    valued = pd.to_datetime(out["AsOf"])
    out = pd.DataFrame({"Shares": out["Shares"].astype(float), "SharesAsOf": dated})
    now = {} if closes is None else closes.set_index(["Symbol", "Date"])["Close"].to_dict()
    splits = clean_splits(actions)
    splits = splits[splits["Symbol"].isin(out.index)]
    for sym, day, ratio in zip(splits["Symbol"], splits["Date"], splits["Split"]):
        restated = now.get((sym, valued[sym]))
        applied = restated is not None and "Close" in was and _near(was.at[sym, "Close"], restated, 0.02)
        if day > valued[sym] and not applied:
            out.at[sym, "Shares"] *= ratio
    return out


def main() -> int:
    syms = pd.read_csv(UNIVERSE)["Yahoo"].tolist()
    recent = ps.read_long(start=str(pd.Timestamp.today() - pd.Timedelta(days=20)))
    last = recent.sort_values("Date").groupby("Symbol").tail(1).set_index("Symbol")
    asof = pd.Series(syms, index=syms).map(last["Date"]).dt.strftime("%Y-%m-%d")
    shares = nasdaq_shares().reindex(syms)
    down = not shares.notna().any()
    src = pd.Series("nasdaq", index=syms).where(shares.notna(), "")
    dated = asof.where(shares.notna())
    prior = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["Symbol", "Shares", "AsOf", "Source"])
    actions = ps.read_actions()
    old = carried_shares(prior, actions, recent).reindex(syms)
    lately = clean_splits(actions)
    lately = lately[lately["Date"] > pd.Timestamp(last["Date"].max()) - pd.Timedelta(days=SPLIT_DAYS)]
    fixed = after_split(shares, old["Shares"], lately)
    for s in fixed.index:
        print(f"::warning::{s}: Nasdaq's {shares[s]:,.0f} shares do not fit its split; {fixed[s]:,.0f} used", flush=True)
    shares.loc[fixed.index], src.loc[fixed.index] = fixed, "carried"
    dated.loc[fixed.index] = old["SharesAsOf"].reindex(fixed.index)

    def carry(which: pd.Series) -> None:
        which = which & shares.isna() & old["Shares"].notna()
        shares[which], dated[which], src[which] = old["Shares"][which], old["SharesAsOf"][which], "carried"

    # A member Nasdaq had and now leaves out keeps its last count too: Yahoo's is
    # for those Nasdaq never had, refreshed while Nasdaq answers.
    never = pd.Series(syms, index=syms).map(prior.set_index("Symbol")["Source"]) == "yahoo"
    carry(~never | down)
    missing = shares[shares.isna()].index.tolist()
    if missing:
        y = yahoo_shares(missing)
        shares.loc[y.index] = y
        src.loc[y.index] = "yahoo"
        dated.loc[y.index] = asof.loc[y.index]
        carry(shares.isna())           # Yahoo silent too: the last count, not a blank
    df = pd.DataFrame({"Symbol": syms, "Shares": shares.values, "Source": src.values, "SharesAsOf": dated.values})
    df["Close"] = df["Symbol"].map(last["Close"]).astype(float)
    df["AsOf"] = asof.values
    df["MarketCap"] = (df["Shares"] * df["Close"]).round(0)
    df = df[["Symbol", "Shares", "Close", "MarketCap", "AsOf", "Source", "SharesAsOf"]]
    ps.write_text(df.to_csv(index=False, float_format="%.10g"), OUT)
    gone = df[df["MarketCap"].isna()]["Symbol"].tolist()
    print(f"market caps: {df['MarketCap'].notna().sum()}/{len(df)} "
          f"(nasdaq {int((df['Source'] == 'nasdaq').sum())}, yahoo {int((df['Source'] == 'yahoo').sum())}, "
          f"carried {int((df['Source'] == 'carried').sum())}); "
          f"none for: {' '.join(gone) or '-'}")
    if down:
        # The newest carried count: when Nasdaq last answered.
        newest = df.loc[df["Source"] == "carried", "SharesAsOf"].max()
        print(f"::warning::Nasdaq's screener did not answer; share counts carried from {newest}, "
              "valued at the latest close.")
        if pd.isna(newest) or pd.Timestamp(last["Date"].max()) - pd.Timestamp(newest) > pd.Timedelta(days=MAX_CARRY_DAYS):
            print(f"::error::No share counts from Nasdaq for more than {MAX_CARRY_DAYS} days.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
