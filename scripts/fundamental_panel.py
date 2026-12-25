"""What was known about each company at a session: the SEC table of
scripts/sync_fundamentals.py lined up with the price store, and market values.

Research only (docs/MOMENTUM_PREREG.md, stage 11).

A market value is close x diluted shares, both brought to the same basis. Two
things break that: a filer that reports its shares by class or in thousands, and
a name that has left the market, whose stored closes are total-return closes (no
dividend or split rows), so that its early closes are too low. The public float
each 10-K states (the shares outsiders hold, in dollars) can never exceed the
whole company's value, so where close x shares falls below it, the value is
rebuilt from the float instead. A name that has left the market has no record
of a share consolidation either (Chesapeake's 200 for 1 in 2020), which makes
its early closes too high: many times the float, it is rebuilt too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STALE_DAYS = 200                               # the newest reported period may be this old, no older
FLOAT_SHARE = 0.85                             # below this share of the float-based value, ours is wrong
FLOAT_TIMES = 8.0                              # above this many times it, a consolidation is missing (names gone)
# Events Yahoo writes as one ratio that hold a share consolidation AND a spin-off: the consolidation alone.
CONSOLIDATIONS = {
    ("ITT", "2011-11-01"): 1 / 2, ("LDOS", "2013-09-30"): 1 / 4, ("WTW", "2016-01-05"): 0.3775,
    ("JCI", "2016-09-06"): 0.955, ("HLT", "2017-01-04"): 1 / 3, ("FERG", "2018-06-11"): 0.947,
    ("DD", "2019-06-03"): 1 / 3, ("SLG", "2021-01-21"): 0.971, ("SLG", "2022-01-24"): 0.970,
    ("HON", "2026-06-29"): 1 / 2, ("GOOGL", "2014-04-03"): 1.998,
}


def events(actions: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """Symbol, Date, Price (the factor earlier closes were divided by) and Shares (by
    which the count of shares really rose)."""
    from src.loaders.price_store import is_clean_ratio

    s = actions[(actions["Split"] > 0) & (actions["Split"] != 1)]
    real = [CONSOLIDATIONS.get((r.Symbol, str(r.Date.date())), r.Split if is_clean_ratio(r.Split) else 1.0)
            for r in s.itertuples()]
    a = pd.DataFrame({"Symbol": s["Symbol"], "Date": s["Date"], "Price": s["Split"], "Shares": real})
    c = pd.DataFrame({"Symbol": corrections["Symbol"], "Date": pd.to_datetime(corrections["ExDate"]),
                      "Price": 1 / corrections["Factor"], "Shares": 1.0})
    return pd.concat([a, c], ignore_index=True).sort_values(["Symbol", "Date"], ignore_index=True)


def float_dates(floats: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Each stated float with the day it was measured. The form asks for the end of
    the second quarter; a filer that writes the year's end there is put back six
    months. A figure repeated from the year before is dropped."""
    f = floats.sort_values(["Symbol", "end"])
    f = f[f["val"] != f.groupby("Symbol")["val"].shift()]
    f = f.merge(fund[["Symbol", "filed", "period"]], on=["Symbol", "filed"], how="left")
    year_end = (f["end"] - f["period"]).dt.days.abs() <= 10
    f["day"] = f["end"].where(~year_end, f["end"] - pd.DateOffset(months=6))
    return f.sort_values(["Symbol", "day"])[["Symbol", "day", "val"]].reset_index(drop=True)


def float_multiples(days: np.ndarray, floats: np.ndarray, closes: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Float / stored close on ``grid``, straight lines in logs between the dated
    figures and flat outside them. A figure out by tenfold against the company's
    others was typed in the wrong unit and is left out."""
    a = np.log10(floats / closes)
    good = np.isfinite(a) & (np.abs(a - np.nanmedian(a)) < 1)
    if not good.any():
        return np.full(len(grid), np.nan)
    return 10 ** np.interp(grid.astype(float), days[good].astype(float), a[good])


class Panel:
    """``at(i)``: the figures known at the close of row i, one row a column of prices."""

    def __init__(self, fund: pd.DataFrame, floats: pd.DataFrame, split_close: pd.DataFrame, ev: pd.DataFrame,
                 companies: pd.Series, gone: np.ndarray):
        self.cols, self.idx = split_close.columns, split_close.index
        self.px = split_close.ffill(limit=5).to_numpy(float)
        fund = fund[fund["Symbol"].isin(self.cols)].sort_values("filed")
        self.gone = gone                                         # no dividend or split rows
        self.fund, self.company = fund, companies.reindex(self.cols).to_numpy()
        self.ev = {s: g for s, g in ev[ev["Symbol"].isin(self.cols)].groupby("Symbol")}
        # Closes with spin-offs put back: times today's count of shares, the company's value on the day.
        self.worth = self.px.copy()
        for s, g in self.ev.items():
            j = self.cols.get_loc(s)
            for e in g.itertuples():
                self.worth[self.idx < e.Date, j] *= e.Price / e.Shares
        self.outside = np.full(self.px.shape, np.nan)            # value held by outsiders, day by day
        grid = self.idx.to_numpy().astype("datetime64[D]").astype(int)
        for s, g in float_dates(floats[floats["Symbol"].isin(self.cols)], fund).groupby("Symbol"):
            j = self.cols.get_loc(s)
            at = self.idx.searchsorted(g["day"], side="right") - 1
            ok = (at >= 0) & np.isfinite(self.px[np.maximum(at, 0), j])
            if ok.any():
                self.outside[:, j] = self.worth[:, j] * float_multiples(
                    grid[at[ok]], g["val"].to_numpy(float)[ok], self.worth[at[ok], j], grid)

    def at(self, i: int) -> pd.DataFrame:
        day = self.idx[i]
        # Filed before the day: a filing of the day itself may have come after the close.
        k = self.fund[self.fund["filed"] < day].drop_duplicates("Symbol", keep="last")
        k = k[(day - k["period"]).dt.days <= STALE_DAYS].set_index("Symbol").reindex(self.cols).copy()
        shares = k["shares"].fillna(k["cover_shares"]).to_numpy(float).copy()
        for j in np.flatnonzero(k["filed"].notna() & self.cols.isin(list(self.ev))):
            e = self.ev[self.cols[j]]                            # splits since the count was filed
            shares[j] *= e.loc[e["Date"] > k["filed"].iloc[j], "Shares"].prod()
        own, outside = self.worth[i] * shares, self.outside[i]
        k["cap_shares"] = own
        with np.errstate(invalid="ignore"):
            k["rebuilt"] = np.isfinite(outside) & (~(own >= FLOAT_SHARE * outside)
                                                   | (self.gone & (own > FLOAT_TIMES * outside)))
        k["cap"] = np.where(k["filed"].notna(), np.where(k["rebuilt"], outside, own), np.nan)
        return k
