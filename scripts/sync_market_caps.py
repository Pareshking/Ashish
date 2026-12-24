"""Market capitalisation for the S&P 1500.

Nasdaq.com's screener serves every US-listed stock's market cap and last sale
in one request. The share count is taken as marketCap / lastsale (both from the
same Nasdaq row) and valued at OUR latest stored close, so the cap is dated to
the same session as the ranking. A member Nasdaq leaves blank (Brown-Forman B,
10 Nov 2026) is asked of Yahoo (``fast_info``: shares outstanding).

When Nasdaq does not answer (it timed out on every nightly run from 17 Dec
2026), the last share counts are carried forward, multiplied by any split since,
and valued at the latest close; only members with no earlier count are asked of
Yahoo. Yahoo does not stand in for the whole list: on 24 Dec 2026 it was more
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
import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.loaders import price_store as ps  # noqa: E402

URL = "https://api.nasdaq.com/api/screener/stocks"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/124 Safari/537.36", "Accept": "application/json"}
OUT = os.path.join(ROOT, "data", "market_caps.csv")
UNIVERSE = os.path.join(ROOT, "data", "universe.csv")
TIMEOUT = 30                   # it answers in seconds or not at all
ATTEMPTS = 2
MAX_CARRY_DAYS = 30            # buybacks and issues move a count slowly; a month is enough


def nasdaq_shares() -> pd.Series:
    for attempt in range(ATTEMPTS):
        try:
            r = requests.get(URL, params={"tableonly": "true", "download": "true"}, headers=HEADERS, timeout=TIMEOUT)
            r.raise_for_status()
            rows = r.json()["data"]["rows"]
            break
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            print(f"Nasdaq screener attempt {attempt + 1} failed: {type(exc).__name__}", flush=True)
    else:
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


def carried_shares(old: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """The committed share counts (index Symbol: Shares, SharesAsOf), restated
    for splits after the file's close (AsOf, which every write moves on, so a
    split is applied once however many nights the count is carried). Yahoo writes
    a spin-off as a fractional split (IP 1.118, 7 Dec 2026); that leaves the
    count alone."""
    out = old.dropna(subset=["Shares"]).set_index("Symbol")
    dated = out["SharesAsOf"] if "SharesAsOf" in out else out["AsOf"]
    valued = pd.to_datetime(out["AsOf"])
    out = pd.DataFrame({"Shares": out["Shares"].astype(float), "SharesAsOf": dated})
    splits = actions[(actions["Split"] > 0) & actions["Split"].map(ps.is_clean_ratio)
                     & actions["Symbol"].isin(out.index)]
    for sym, day, ratio in zip(splits["Symbol"], splits["Date"], splits["Split"]):
        if day > valued[sym]:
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
    if down and os.path.exists(OUT):
        old = carried_shares(pd.read_csv(OUT), ps.read_actions()).reindex(syms)
        shares, dated = old["Shares"], old["SharesAsOf"]
        src = src.mask(shares.notna(), "carried")
    missing = shares[shares.isna()].index.tolist()
    if missing:
        y = yahoo_shares(missing)
        shares.loc[y.index] = y
        src.loc[y.index] = "yahoo"
        dated.loc[y.index] = asof.loc[y.index]
    df = pd.DataFrame({"Symbol": syms, "Shares": shares.values, "Source": src.values, "SharesAsOf": dated.values})
    df["Close"] = df["Symbol"].map(last["Close"]).astype(float)
    df["AsOf"] = asof.values
    df["MarketCap"] = (df["Shares"] * df["Close"]).round(0)
    df = df[["Symbol", "Shares", "Close", "MarketCap", "AsOf", "Source", "SharesAsOf"]]
    df.to_csv(OUT, index=False, float_format="%.10g")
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
