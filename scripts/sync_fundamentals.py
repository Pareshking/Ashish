#!/usr/bin/env python3
"""Point-in-time fundamentals of the S&P 500's members, from the SEC's XBRL API.

    python scripts/sync_fundamentals.py fetch --cache DIR      # data.sec.gov, about 3 minutes
    python scripts/sync_fundamentals.py build --cache DIR      # one row a company and filing date

Source: https://data.sec.gov/api/xbrl/companyfacts (public domain, no key). Every
figure carries the date it was filed. A row of the built table holds what the
filings up to ``filed`` said, and nothing later: use it from the NEXT session.
Research only (docs/MOMENTUM_PREREG.md, stage 11); no page and no live rule reads it.

``data/member_ciks.csv`` says which SEC filers stand behind each stored symbol.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CIKS = ROOT / "data" / "member_ciks.csv"
API = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
HEADERS = {"User-Agent": "ResearchClient/1.0"}
PAUSE = 0.2                                   # five calls a second; the SEC allows ten

# Concept: the tags that say it, the preferred first; the one with the newest period wins.
FLOWS = {
    "ni": ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
           "NetIncomeLossAvailableToCommonStockholdersDiluted", "ProfitLoss"),
    "rev": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
            "RevenuesNetOfInterestExpense", "RegulatedAndUnregulatedOperatingRevenue", "SalesRevenueServicesNet",
            "RealEstateRevenueNet", "HealthCareOrganizationRevenue"),
    "cogs": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
             "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"),
    "gp": ("GrossProfit",),
    "opinc": ("OperatingIncomeLoss",),
    "pretax": ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
    "interest": ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense",
                 "InterestExpenseOperating"),
    "da": ("DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "DepreciationAndAmortization", "DepreciationAmortizationAndOther"),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "div": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"),
    "buyback": ("PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"),
    "issue": ("ProceedsFromIssuanceOfCommonStock", "ProceedsFromStockOptionsExercised",
              "ProceedsFromIssuanceOrSaleOfEquity",
              "ProceedsFromIssuanceOfSharesUnderIncentiveAndShareBasedCompensationPlansIncludingStockOptions"),
}
LEVELS = {
    "assets": ("Assets",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "pref": ("PreferredStockValue", "PreferredStockValueOutstanding"),
    "minority": ("MinorityInterest",),
    "ca": ("AssetsCurrent",), "cl": ("LiabilitiesCurrent",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
    "ltd": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebt",
            "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", "LongTermNotesPayable",
            "SeniorLongTermNotes", "UnsecuredLongTermDebt"),
    "std": ("DebtCurrent", "LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "ShortTermBorrowings"),
    "ppe": ("PropertyPlantAndEquipmentNet",
            "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"),
}
SHARES = ("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic",
          "WeightedAverageNumberOfShareOutstandingBasicAndDiluted")
WANTED = {t for group in (FLOWS, LEVELS) for tags in group.values() for t in tags} | set(SHARES)
DEI = "EntityCommonStockSharesOutstanding"
FLOAT = "EntityPublicFloat"                   # market value held by outsiders, once a year, on the cover of the 10-K


# ── fetch ────────────────────────────────────────────────────────────────────

def cmd_fetch(args) -> int:
    import requests

    out = Path(args.cache) / "facts"
    out.mkdir(parents=True, exist_ok=True)
    ciks = sorted(set(pd.read_csv(CIKS)["CIK"].astype(int)))
    lock, state, session = threading.Lock(), {"next": 0.0}, requests.Session()
    session.headers.update(HEADERS)

    def one(cik: int) -> str | None:
        path = out / f"{cik}.parquet"
        if path.exists() and not args.refresh:
            return None
        for attempt in range(4):
            with lock:
                wait = state["next"] - time.time()
                state["next"] = max(state["next"], time.time()) + PAUSE
            time.sleep(max(wait, 0))
            try:
                r = session.get(API.format(cik), timeout=60)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 404:
                return f"{cik}: no XBRL facts"
            if r.status_code == 200:
                rows = facts_rows(cik, r.json())
                pd.DataFrame(rows, columns=["cik", "tag", "unit", "start", "end", "val", "filed"]).to_parquet(path)
                return None
            time.sleep(10 * (attempt + 1))
        return f"{cik}: refused after retries"

    with ThreadPoolExecutor(5) as pool:
        notes = [n for n in pool.map(one, ciks) if n]
    print(f"{len(ciks)} filers; " + ("; ".join(notes) or "all read"))
    return 1 if any("refused" in n for n in notes) else 0


def facts_rows(cik: int, j: dict) -> list[tuple]:
    rows = []
    for tag, v in (j["facts"].get("us-gaap") or {}).items():
        if tag in WANTED:
            for unit, facts in v["units"].items():
                rows += [(cik, tag, unit, f.get("start"), f["end"], float(f["val"]), f["filed"]) for f in facts]
    for tag, unit in ((DEI, "shares"), (FLOAT, "USD")):
        for f in ((j["facts"].get("dei") or {}).get(tag) or {}).get("units", {}).get(unit, []):
            rows.append((cik, tag, unit, None, f["end"], float(f["val"]), f["filed"]))
    return rows


# ── build ────────────────────────────────────────────────────────────────────

def quarters(known: dict) -> dict[pd.Timestamp, float]:
    """End date -> the three months to it, stated or as the difference of two
    year-to-date figures with the same start (the fourth quarter, cash flows)."""
    out, by_start = {}, {}
    for (start, end), val in known.items():
        days = (end - start).days
        if 75 <= days <= 105:
            out[end] = val
        by_start.setdefault(start, []).append((end, val))
    for facts in by_start.values():
        facts.sort()
        for (e0, v0), (e1, v1) in zip(facts, facts[1:]):
            if 75 <= (e1 - e0).days <= 105:
                out.setdefault(e1, v1 - v0)
    return out


def last_year(known: dict, q: dict, end: pd.Timestamp) -> float:
    """The twelve months to ``end``: stated, else four quarters, else
    last year + this year to date - the same part of last year."""
    for (start, e), val in known.items():
        if e == end and 350 <= (e - start).days <= 380:
            return val
    ends = sorted((e for e in q if e <= end), reverse=True)[:4]
    if len(ends) == 4 and ends[0] == end and 255 <= (ends[0] - ends[3]).days <= 290:
        return sum(q[e] for e in ends)
    ytd = sorted(((e - s).days, s, v) for (s, e), v in known.items() if e == end and (e - s).days < 300)
    if ytd:
        days, start, val = ytd[-1]
        year = [v for (s, e), v in known.items() if 350 <= (e - s).days <= 380 and abs((start - e).days) <= 7]
        same = [v for (s, e), v in known.items() if abs((e - s).days - days) <= 10 and 355 <= (end - e).days <= 375]
        if year and same:
            return year[-1] + val - same[-1]
    return math.nan


def near(facts: dict, when: pd.Timestamp, tol: int) -> float:
    best = min(facts, key=lambda e: abs((e - when).days), default=None)
    return facts[best] if best is not None and abs((best - when).days) <= tol else math.nan


def company(facts: pd.DataFrame) -> pd.DataFrame:
    """One row a filing date: the latest figures the filings up to it gave."""
    f = facts[facts["unit"].isin(["USD", "shares"])].sort_values(["filed", "end"])
    dur: dict[str, dict] = {}
    lev: dict[str, dict] = {}
    rows, before_count = [], math.nan
    for filed, g in f.groupby("filed", sort=True):
        for r in g.itertuples():
            if pd.isna(r.start):
                lev.setdefault(r.tag, {})[r.end] = r.val
            else:
                dur.setdefault(r.tag, {})[(r.start, r.end)] = r.val
        assets = lev.get("Assets", {})
        periods = [e for t in FLOWS["ni"] for _s, e in dur.get(t, {})]
        if not periods or not assets:
            continue
        end = max(*periods, *assets)                     # the newest reported period
        prev = end - pd.DateOffset(years=1)
        row = {"filed": filed, "period": end}
        for name, tags in FLOWS.items():
            # The first tag that covers the newest period alone; failing that, all of them
            # together (the year under one tag and this year to date under its successor).
            joint = {k: v for t in reversed(tags) for k, v in dur.get(t, {}).items()}
            for known in [*(dur.get(t, {}) for t in tags), joint]:
                if not any(e == end for _s, e in known):
                    continue
                q = quarters(known)
                ttm = last_year(known, q, end)
                if math.isnan(ttm):
                    continue
                row[name] = ttm
                ends = [e for e in known_ends(known) if 355 <= (end - e).days <= 375]
                row[f"{name}_1y"] = last_year(known, q, ends[-1]) if ends else math.nan
                if name == "ni":
                    row.update(surprise(q, end))
                break
        for name, tags in LEVELS.items():
            for t in tags:
                v = near(lev.get(t, {}), end, 10)
                if not math.isnan(v):
                    row[name], row[f"{name}_1y"] = v, near(lev[t], prev, 20)
                    break
        for t in SHARES:
            s = {k: v for k, v in dur.get(t, {}).items() if k[1] == end and v > 0}
            if s:
                newest = max(s)                          # the shortest period to the end
                row["shares"] = s[newest]
                before = {k: v for k, v in dur[t].items() if 355 <= (end - k[1]).days <= 375 and v > 0
                          and abs((k[1] - k[0]).days - (newest[1] - newest[0]).days) <= 10}
                row["shares_1y"] = before[max(before)] if before else math.nan
                break
        d = lev.get(DEI, {})
        if d:
            row["cover_shares"] = d[max(d)]
        if "shares" in row:
            row["shares"] = count_of_shares(row["shares"], row.get("cover_shares", math.nan), before_count)
            before_count = row["shares"]
        rows.append(row)
    return pd.DataFrame(rows)


def count_of_shares(stated: float, cover: float, before: float) -> float:
    """``stated``, put right when the filer tagged it in thousands or millions: only
    when that brings it within a factor of two of the cover page's count or of the
    filing before, and as it stands it is near neither."""
    known = [x for x in (cover, before) if x > 0]
    if not stated > 0 or not known or any(0.5 < stated / x < 2 for x in known):
        return stated
    for unit in (1e3, 1e6, 1e-3, 1e-6):
        if any(0.5 < stated * unit / x < 2 for x in known):
            return stated * unit
    return stated


def known_ends(known: dict) -> list[pd.Timestamp]:
    return sorted({e for _s, e in known})


def surprise(q: dict, end: pd.Timestamp) -> dict:
    """The quarter's net income against the same quarter a year before, and the
    spread of the changes before it (at most eight, at least four)."""
    diffs = {}
    for e in sorted(q)[-10:]:                    # the quarter, the eight before it and one to spare
        v = q[e]
        b = near(q, e - pd.DateOffset(years=1), 10)
        if not math.isnan(b):
            diffs[e] = v - b
    if end not in diffs:
        return {}
    past = [diffs[e] for e in sorted(diffs) if e < end][-8:]
    sd = pd.Series(past).std() if len(past) >= 4 else math.nan
    return {"dni": diffs[end], "dni_sd": sd}


def _build(item: tuple[str, list[int], str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol, ciks, folder = item
    parts = [pd.read_parquet(p) for c in ciks if (p := Path(folder) / f"{c}.parquet").exists()]
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    f = pd.concat(parts, ignore_index=True)
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c])
    out = company(f[f["tag"] != FLOAT])
    out.insert(0, "Symbol", symbol)
    held = f[f["tag"] == FLOAT].sort_values("filed").drop_duplicates("end")
    return out, held[held["val"] > 0].assign(Symbol=symbol)[["Symbol", "end", "val", "filed"]]


def cmd_build(args) -> int:
    table = pd.read_csv(CIKS)
    folder = str(Path(args.cache) / "facts")
    items = [(s, list(g["CIK"].astype(int)), folder) for s, g in table.groupby("Symbol")]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [p for p in pool.map(_build, items, chunksize=8) if len(p[0])]
    pd.concat([p[1] for p in parts], ignore_index=True).to_parquet(Path(args.cache) / "floats.parquet", index=False)
    out = pd.concat([p[0] for p in parts], ignore_index=True).sort_values(["Symbol", "filed"])
    path = Path(args.cache) / "fundamentals.parquet"
    out.to_parquet(path, index=False)
    print(f"{path}: {len(out)} rows, {out['Symbol'].nunique()} symbols, filed {out['filed'].min().date()} "
          f"to {out['filed'].max().date()}, {os.path.getsize(path) / 1e6:.1f} MB")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "build"):
        sp = sub.add_parser(name)
        sp.add_argument("--cache", required=True)
        sp.add_argument("--refresh", action="store_true")
        sp.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    return {"fetch": cmd_fetch, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
