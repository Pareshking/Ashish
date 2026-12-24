"""Nasdaq.com's public JSON API: one client for every script that asks it.

From 17 Dec 2026 Nasdaq.com left requests from Python's ``requests`` hanging
until they timed out, whatever the User-Agent, and answered the same request in
under half a second when the TLS handshake was a browser's (24 Dec 2026: 6 of 6
answered, against a timeout in the same minute). ``curl_cffi``, which yfinance
already uses for Yahoo, makes that handshake. Decided by the owner, 24 Dec 2026.

It can stop working any day. Every caller must cope with NasdaqUnavailable, and
none may treat silence as agreement.
"""

from __future__ import annotations

import time

import pandas as pd

BASE = "https://api.nasdaq.com/api/"
TIMEOUT = 30
ATTEMPTS = 3


class NasdaqUnavailable(RuntimeError):
    """No usable answer after ATTEMPTS tries."""


def _get(url: str, params: dict):
    from curl_cffi import requests

    return requests.get(url, params=params, impersonate="chrome", timeout=TIMEOUT)


def get_json(path: str, params: dict | None = None) -> dict:
    """The decoded answer to ``path``. An unknown symbol is an answer (its
    ``data`` is None), not a failure."""
    last = ""
    for attempt in range(ATTEMPTS):
        try:
            r = _get(BASE + path, params or {})
            if r.status_code == 200:
                out = r.json()
                if isinstance(out, dict):
                    return out
                last = "not a JSON object"
            else:
                last = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001 - network and decoding faults alike
            last = type(exc).__name__
        if attempt + 1 < ATTEMPTS:
            time.sleep(2 ** attempt)
    raise NasdaqUnavailable(f"{path}: {last}")


def history(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Date, Symbol, High, Low, Close, Volume from ``start``, oldest first;
    empty when Nasdaq does not serve the symbol. ``end`` should be today: a
    window that ends in the past returns nothing."""
    rows = []
    # A share class is usually BRK.B; Brown-Forman's answers only as BF%sl%B.
    for name in dict.fromkeys([symbol.replace("-", "."), symbol.replace("-", "%25sl%25")]):
        data = get_json(f"quote/{name}/historical",
                        {"assetclass": "stocks", "fromdate": start, "todate": end, "limit": 9999}).get("data") or {}
        rows = (data.get("tradesTable") or {}).get("rows") or []
        if rows:
            break
    cols = ["Date", "Symbol", "High", "Low", "Close", "Volume"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    out = pd.DataFrame({c: pd.to_numeric(df[c.lower()].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
                        for c in cols[2:]})
    out.insert(0, "Symbol", symbol)
    out.insert(0, "Date", pd.to_datetime(df["date"], format="%m/%d/%Y"))
    return out.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)
