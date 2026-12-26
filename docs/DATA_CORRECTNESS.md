# Data correctness

How the US data is sourced and checked, what was decided, and what is known
not to be checked. Update with every change to a source or a rule.

_Last updated: 2026-12-25_

## Sources

| Data | Source | Why | Cross-check |
|---|---|---|---|
| Daily OHLCV, split-adjusted | Yahoo via `yfinance` | Only free source with full history (1962+) for all 1,500 | Nasdaq.com historical API (official closes, 10 years) on a rotating sample; Polygon grouped-daily / Alpaca when keys exist |
| Dividends, splits | Yahoo via `yfinance` (`actions`) | Same calls as the prices | Price-jump audit: a one-day move beyond the threshold with no matching action is flagged |
| Membership, GICS sector and sub-industry | Wikipedia's S&P 500 / 400 / 600 lists (`scripts/sync_universe.py`) | S&P DJI publishes no free constituent file; yfinance has no membership endpoint | Row-count bounds per index; iShares / SPDR fund holdings (to do) |
| Benchmark | SPTM (SPDR Portfolio S&P 1500 Composite ETF), adjusted close | Yahoo's `^SP1500` has one row and no history (probed 10 Nov 2026) | `^GSPC`, `^SP400`, `^SP600` price indices |
| Trading calendar | `exchange_calendars` XNYS | NYSE publishes holidays and early closes years ahead | — |

## Findings from the 10 Nov 2026 probes (this session's network)

- Yahoo chart API: reachable. `yf.download` of 200 random members, full history,
  in 37 s; none empty. AAPL 9 Nov close 350.69 on Yahoo and on Nasdaq.com.
- Nasdaq.com historical API: reachable, 2,513 AAPL rows from 9 Nov 2016,
  split-adjusted official closes. One request per symbol.
- Stooq: connection reset from this session's proxy. Not usable here; not
  tested from GitHub Actions.
- Polygon, Alpaca: reachable, 401 without keys (owner to create free accounts).
- Wikipedia: S&P 500 503 rows, S&P 400 400, S&P 600 603 (1,502 symbols after
  removing names listed on two pages mid-move). The 400 and 600 pages carry a
  change log (626 and 491 rows); the 500 page no longer does.
- `^SP1500`: 1 row. `^SP1000`: rejects `period=max`. `^SP400`/`^MID` from 1981,
  `^SP600` from 1989, `^GSPC` from 1927.

## Backfill and audit, 10 Nov 2026

- Backfill from 2008-01-02 to 2026-11-09: 1,501 of 1,502 symbols, 6,043,329 rows,
  70 MB on disk (18 year files, 10 month files, 6 day files). **CWEN-A**
  (Clearway Energy class A): Yahoo returns no data under that ticker; not yet
  resolved.
- `scripts/audit_prices.py`, first run: 0 bounds faults; 402 one-day moves
  beyond 45% (24 in the last 400 sessions), reported not failed; 13 spikes, all
  before the last 400 sessions; 27 split-ratio moves, 25 old, 2 recent.
- The two recent ones, CORT 2025-12-31 (x0.496) and PRIM 2026-05-06 (x0.499),
  are real: Nasdaq.com shows -50.4% and -50.1% on the same sessions.
- Old split-day findings show Yahoo **does not adjust spin-offs**: EXPE
  2011-12-21 (TripAdvisor spin-off) has a 1-for-2 split and a $15.125
  "dividend" recorded, and the price still halves; SBRA 2010-11-16 likewise.
  IVT 2021-08-06 is junk from before the listing (zero volume). They cannot
  reach the 12-month ranking or the 6-month backtest; they would reach a long
  research backtest. Listed in the audit report; EXPE corrected on 25 Dec 2026
  ("Older spin-off days"), SBRA not.
- Nasdaq.com API: a window whose end date is in the past returns no rows;
  windows must end today (handled in both scripts).

## Nasdaq cross-check, first run (10 Nov 2026): FAILED

150 random members, 336,125 (symbol, session) closes since Nov 2016:
**96.60% within 0.5%** of Nasdaq.com's official close; the pass mark is 99.5%.
3 symbols not served by Nasdaq. Worst agreement (closes within / compared):
HON 94/2512, FTV 344/2512, CBSH 988/2512, ADEA 1029/2512, O 1251/2512,
ZWS 1280/2512, HWM 1661/2512, TRN 2015/2512; SIRI worst 925% on 2024-09-10.

Lead, not yet evidence: these are companies with spin-offs, mergers or stock
dividends (Honeywell: Resideo/Garrett 2018, Solstice 2025; Fortive: Vontier
2020; Realty Income: Orion 2021; Howmet: Arconic 2020; Commerce Bancshares:
annual 5% stock dividends; Sirius XM: Liberty merger 2024). Nasdaq's series
appears adjusted for them and Yahoo's is not. **Open (B3): measure agreement
inside the last 400 sessions (what the ranking reads) and name each recent
event; decide a correction source before the site is linked.**

## Nasdaq cross-check, recent window (10 Nov 2026, iteration 2)

Same 150 symbols, last 400 sessions: 58,493 closes, **99.38% within 0.5%**
(bar 99.5%). Only two symbols disagree, and the earlier lead ("Yahoo does
not adjust spin-offs") is **wrong for both**:

- **HON**: Nasdaq.com's close goes 464.42 (2026-06-26) to 227.80
  (2026-06-29); Yahoo's is continuous (243.53 to 227.80) and records a split
  on 2026-06-29. Yahoo has adjusted the history for a separation, Nasdaq.com
  has not. For momentum the adjusted series is the right one (a holder kept
  the distributed shares). Event name not confirmed against a filing.
- **FTV**: Ralliant spin-off 2025-06-30; both adjust, factors 3.7% apart
  (Yahoo records a 1.327 split). Which is right is not checked.

Yahoo records recent spin-offs as fractional splits and adjusts by them; the
old unadjusted cases (EXPE 2011) predate that. Both are listed in
`data/nasdaq_exceptions.csv` with their evidence; the check reports their
earlier closes apart. Also: INTC's 2026-06-30 high 142.35 in
`data/all_time_highs.csv` equals Nasdaq.com's high for that session.

Rerun with the reviewed exceptions (same 150 symbols, 10 Nov 2026): **last 400
sessions 58,131 closes, 100.0000% within 0.5%** (HON's and FTV's closes before
their events left out and listed: 306 and 56 in the window). Whole ten years:
97.93% within 0.5% (the old spin-off and merger cases, SIRI, ADEA, CBSH, HWM,
O, ZWS..., reported, not failing). Not checked: the other ~1,350 symbols
(a sample rotates daily once the workflow runs).

## Momentum health and survivorship (10 Nov 2026)

`scripts/build_momentum_health.py --check-french`: this site's top-minus-bottom
fifth spread, scored each month-end since 2010 on TODAY's S&P 1500 list,
against Kenneth French's US momentum factor (UMD, Tuck data library, built on
CRSP with delisted stocks): 200 months, correlation 0.54 monthly (0.59 over 12
months), same sign 78%; mean -0.76 pts a month against UMD's +0.31. Paresh's
equivalent check (IIMA, point-in-time lists) was 0.83. The sign of the mean is
the survivorship bias, measured: the past losers in today's list are the ones
that came back. Decision: the Dashboard shows UMD, not our spread, until
point-in-time membership can carry it. The same bias is in the replayed record
months (Jan-Oct 2026, ten months, much less exposed than 16 years) and the
Backtest's History mode, and both say so.

**Rebuilt 26 Dec 2026.** The rule was corrected on 25 Dec (only the index's own
members are scored; before, every stock in the store was, 1,509 in Jan 2010 for
1,050 now), but the file waited for the monthly job, so the Dashboard still read
the old one, with a bottom fifth of +112.6% for Nov 2020 (now +26.6%). Against
UMD: correlation 0.76 monthly (0.60 before), mean -0.15 pts a month (-0.51
before) against +0.27. French's own file changed in 139 of the 200 past months
since our last download, by at most 0.59 pts. The Dashboard still shows UMD. Not
checked: which single prices made the old Nov 2020 figure.

## Point-in-time membership from Dec 2019 (10 Nov 2026, TODO B18)

`scripts/build_membership_history.py`: the S&P 500, 400 and 600 lists as Wikipedia showed them at each
month-end close since 31 Dec 2019 (the last revision saved by 16:00 New York that day; 1,268 / 590 / 720
revisions read, 83 month-ends each). Result: 83 change dates, 2,111 symbols ever, 1,475-1,506 members a
month-end (early months a little short: the 400 page then held 391-393 rows).

- **S&P 600, Dec 2019 - Feb 2021 (15 month-ends):** the page then held a stale S&P 1000 list (955-1,066
  rows, still carrying 18-22 S&P 500 names). Those month-ends are rebuilt instead by undoing the 600 page's
  dated change log from 31 Mar 2021. Checked on real snapshots: undoing the log from Dec 2022 to Mar 2021
  agrees on 592 of 601 names, Dec 2023 to Dec 2022 on 590, Dec 2025 to Dec 2024 on 586 of 602.
- **Ticker renames** (51) matched on the SEC CIK in Wikipedia's tables where present (Anthem->ELV,
  Alliance Data->BFH, FB->META, UTX->RTX...), else on the company name; a match where both tickers were
  listed at the same month-end is rejected. Rejected by hand with reasons: IBTX (not INDB), SIX (merged
  into Cedar Fair, FUN's earlier prices are Cedar Fair's).
- **Former members' prices** (`scripts/sync_former_members.py`, `data/former_members.csv`): of 609, 173
  priced from Yahoo, 51 renamed into today's members, 41 rejected as reused tickers (Yahoo's prices start
  after the membership spell), **344 with no data at Yahoo** (acquired or delisted: CXO, XLNX, ATVI, MDC,
  WRK, ...); Nasdaq.com serves none of the five tried. Member-months with prices: 79.1% (Jan 2020) rising
  to 91.2% (Jan 2024), mean 88.9%. Unpriced members are left out of each month's scoring.
- **The bias, measured again** (top-minus-bottom fifth by our score against Kenneth French's UMD, Feb 2020
  - Sep 2026, 80 months): today's list -1.02%/month (corr 0.56) -> point-in-time **+0.26%/month against
  UMD's +0.24 (corr 0.77)**. Most of the survivorship bias is gone; the 11% unpriced remains a lead to close
  (Tiingo's free tier serves delisted US tickers, 500 a month: needs the owner's key; Stooq from GitHub
  Actions, untested).
- **Second source for delisted members** (owner's suggestion, 10 Nov 2026: public GitHub datasets).
  `scripts/import_former_members_github.py` reads **Stonks/tickers** (per-ticker CSVs by exchange) through
  raw.githubusercontent.com. What it is, checked on 30 current members against our Yahoo store: Yahoo's
  ADJUSTED prices as of a 10 Oct 2023 snapshot (non-dividend payers equal ours exactly: META, LSCC, PENN,
  IPGP, ACAD, ANIP, LRN, VCYT; dividend payers sit below by their dividend factor: IBM 0.81, GS 0.90). So
  the closes are total-return closes, stored as Close with no dividend rows, and every file stops on
  2023-10-10. Of the 385 former members Yahoo lacks: 156 covered for their whole spell, 159 to Oct 2023 only
  (delisted later), 7 rejected (the file starts after the spell: another company), 63 in neither source.
  Member-months priced: mean **97.0%** (Jan 2020 95.8%, lowest 90.5% at Oct 2023 when the snapshot ends).
  Spread re-checked: +0.27%/month against UMD's +0.24 (corr 0.77, 1,442 stocks scored a month). Audit of the
  imported rows since mid-2019: spikes on BBBY (Jan/Feb 2023 meme rallies, real) and four energy names on
  2020-03-13 (plausible); RCM 2022-11-08 x0.502 with no split recorded, explained 26 Dec 2026 (last section; no
  second source serves delisted names). About a third of the files carry no volume (stored as 0; volume
  feeds only the optional liquidity floor). Other GitHub datasets tried (teddykoker/survivorship-free-spy,
  koa-fin/dva, hackingthemarkets/*, jcwill415/*) end in 2018-2022 or hold returns, not prices.
- Not checked: the month-end lists against Wayback Machine snapshots (CDX unreachable from this session);
  the CIK renames individually.

## S&P 500 from Dec 2009; independent cross-checks (10 Nov 2026, TODO B24-B28)

**Membership.** The month-end lists now come from github:fja05680/sp500
(`scripts/import_sp500_history.py`): Andreas Clenow's list from *Trading
Evolved* to 2019, then maintained from S&P's announcements. Against our
Wikipedia revisions for Dec 2019 - Aug 2026 the two agree on 99.97% of
member-months; the 7 month-ends that differ are in
`docs/data_checks/sp500_source_check.csv`. Where checked, S&P Dow Jones's own releases
side with the dataset: Etsy, Teradyne and Catalent joined before the open on
21 Sep 2020 (press.spglobal.com, 4 Sep 2020) and CRH, Carvana and Comfort
Systems on 22 Dec 2025 (press.spglobal.com, 5 Dec 2025), but the Wikipedia
revisions at those month-ends still listed the stocks they replaced. A hand-edited
page lags; a month-end snapshot inherits the lag. The 2020 June change (BIO,
TDY, TYL) and Nov 2025 (SNDK for IPG) were not checked against a release.
After the dataset's last date (18 Aug 2026) our Wikipedia/nightly snapshots
carry on. The S&P 400 and 600 timelines are still Wikipedia's and probably
lag the same way (not measured).

**Prices, checked against github:Johnbrick123/sp500-data** (prices for every
S&P 500 member since 1996; it states each member-day 1970-2024 was compared
with CRSP's daily total return). Its claims were tested here, not taken:
- Cash takeovers end at the offer, within cents: Whole Foods 41.99 (offer 42),
  Monsanto 127.95 (128), Tiffany 131.46 (131.50), Sigma-Aldrich 139.76 (140),
  Pall 127.11 (127.20), XL 57.59 (57.60). The offer prices are from memory,
  not re-read from filings.
- Over each 2010-2019 S&P 500 former member's spell, 643 of 649 symbols agree
  with our Yahoo/Stonks prices (daily-return correlation ≥0.95). The 5 that do
  not are OUR error: CPWR, EP, KG, GENZ, LSI are another company's prices under
  a reused ticker whose new owner's history starts before the old spell, which
  our start-date test cannot see (B26).
- Over 1,604,302 S&P 500 member-days 2010-2024, 126 differ by more than 0.5
  pt after the dividend fix below (136 before).

**Dividend adjustment changed** (B27): the ex-date return is now
(close + dividend) / previous close, the CRSP and S&P convention, not Yahoo's
factor 1 - D / previous close, which overstates a large special (KDP's $103.75
on 10 Jul 2018: +1.8% for the holder, +11.5% by Yahoo's factor). A dividend of
2% or more beside a split ratio no board would declare is a spin-off Yahoo has
written twice and is applied once (DHR 5 Jul 2016: split 1.319 and dividend
24.56 for Fortive; +61% before, +3.6% now, the close's own move).

Licence: none is published; the dataset carries Tiingo (85 of the 153
symbols imported), Quandl WIKI (39), CRSP (26) and other rows. The owner
decided (10 Nov 2026) to commit it with the repository made private
(`scripts/import_former_members_jb.py`; each symbol's sources in
data/former_members.csv). After the import, S&P 500 member-months priced:
99.0% for 2010-2019 (84.7% before) and 99.0% for 2020-2026 (98.5%).

## Market caps without Nasdaq (24 Dec 2026, TODO B48)

Every nightly run read from 22 to 24 Dec (6) hit a read timeout on Nasdaq.com's
screener, and `data/market_caps.csv` last changed in the run of 17 Dec 02:54
UTC. The workflow turned that into a warning, so the file stayed at 16 Dec.
From a development session the same request also fails, while a client with a
browser's TLS handshake was answered once, in 0.4 s: the likely cause is bot
filtering, not confirmed for GitHub's runners.

- **Fallback: the last share counts, at the latest close.** Splits after the
  file's close are applied; a fractional "split" (a spin-off) is not.
  `SharesAsOf` keeps the count's own date; `AsOf` is the close's.
- **Not Yahoo for the whole list:** of 1,402 members compared, 95.9% were within
  1% of Nasdaq's count but 27 were more than 10% away, mostly dual-class
  companies (TKO 0.38, RYAN 0.48, CVNA 0.66), and 83 more were rate-limited.
  WMB (0.49) is not explained by share classes; which source is right is not
  checked.
- Limit: buybacks and issues since `SharesAsOf` are missing. After 30 days the
  run fails.

## Every current member against Nasdaq.com (24 Dec 2026, TODO B48-B52)

**Access.** Nasdaq.com leaves Python's `requests` hanging and answers a browser's
TLS handshake (6 of 6 against a timeout in the same minute). The owner decided
to use it (24 Dec 2026): `src/loaders/nasdaq.py`, one client for all scripts.
It may be blocked again; market caps then carry the last share counts.

**Result.** The last 400 sessions of 1,489 of 1,502 members, 592,133 closes: 99.43%
within 0.5%, and all the rest in 12 symbols, each off by one constant ratio
before one event. (13 not served: 6 acquired, and seven checked below.) After the corrections and the reviewed exceptions: none.

- **Yahoo had no event (corrected):** APTV 1 Apr 2026, CBSH 1 Dec 2026, SKYD
  14 Oct 2026. `data/price_corrections.csv` holds the factor and evidence; the
  stored files stay as Yahoo gave them, and a correction stops applying once
  Yahoo's own move over the event changes. SKYD's is 0.7627, from the
  warrant's 2.20 close on 13 Oct against 9.27: the ex-date close was 7.06. Nasdaq.com's
  0.8199, used here for a few hours, left a false 7% fall.
- **Both adjust, by different factors: Yahoo is right** (`data/nasdaq_exceptions.csv`).
  Exchanges mark a stock down on its ex-date by what the distributed share was
  worth the evening before, when-issued. The value of one spun-off share implied
  by Yahoo's factor, against Nasdaq.com's close for that share the session before:

  | Parent, ex-date | Implied by Yahoo | Close before |
  |---|---|---|
  | BDX 10 Feb 2026 (WAT, already listed) | 327.19-328.14 | 328.14 |
  | FNF 17 Dec 2025 (FG, already listed) | 33.72-34.61 | 34.48 |
  | CMCSA 5 Jan 2026 (VSNT) | 46.05-46.70 | 46.65 |
  | DD 3 Nov 2025 (Q) | 94.97 | 95.00 |
  | FDX 1 Jun 2026 (FDXF) | 159.65-160.19 | 160.37 |
  | FTV 30 Jun 2025 (RAL) | 52.87-52.99 | 52.98 |
  | HON 30 Oct 2025 (SOLS) | 48.58-49.34 | 49.25 |
  | HON 29 Jun 2026 (HONA) | 220.82-220.95 | 221.01 |
  | MIDD 7 Jul 2026 (MFP) | 34.97-35.09 | 35.05 |
  | MSGK 27 Oct 2026 (MSGR) | 189.66-190.10 | 190.00 |
  | REZI 4 Aug 2026 (ADIG) | 22.02-22.05 | 22.06 |
  | SPGI 1 Jul 2026 (MBGL) | 21.78-22.14 | 22.05 |
  | CTVA 1 Oct 2026 (VYLR) | 66.00 | none; first open 66.00 |

  IP (7 Dec 2026) was in this table by mistake: see "Older spin-off days" below.
  The range is the rounding of Yahoo's three-decimal ratio. An earlier note here
  called Yahoo 1.2-3.8 points off: it set the parent's own day beside the day of a
  holder of both shares, which also carries the spun-off share's first session.
  Both are true; the store follows the first throughout, and APTV's correction now
  does too (0.8471, from VGNT's 31.85 on 31 Mar; it was 0.8699). Terms were read as
  search summaries of the filings named in the file, not in full.
- **Other odd ratios in the 400 sessions:** UNIT 0.602 is the Windstream merger's
  0.6029 (company filing, 1 Aug 2025), 0.15% off; TR 1.03 is a 3% stock dividend,
  ex 5 Mar 2026 (Options Clearing Corporation notice 58413).
- **The seven members Nasdaq.com did not serve.** BF-B is served under another
  spelling and agrees on every session compared. CFR, IBOC, IRDM, MKTX, MOG-A and
  TXCP were compared with stockanalysis.com: 252 of 252 sessions each within
  0.02%. That site offers one year, and does not name its price source, so this
  is weaker evidence than Nasdaq.com's.
- **The published record is unaffected.** Replayed with and without the
  corrections, Jan-Nov 2026 is identical to six decimals and equal to the ledger.

**All-time highs.** The nightly file kept the larger of itself and the store, so a
high from before a split never came down (SNDK x8, SITM x3). The store now
decides every high it covers.

**Late sessions.** Yahoo's closes for 15, 17, 18 and 22 Dec were missing for nearly
every member hours after the close; why is not known. Nasdaq.com's settled rows
equal Yahoo's (31 members, 21-23 Dec: closes identical, highs and lows within
0.03%, volumes within 2.1%), so they fill a session Yahoo is short of, except where
Nasdaq.com's previous close is not ours (a split that day). Rehearsed on a copy
of the store with Yahoo cut to 8 of 1,502 for 23 Dec: 1,482 of 1,489 filled in
under 3 minutes, one close (JBLU, a cent) different from Yahoo's.

**When Nasdaq.com has the day.** 24 Dec 2026 (early close, 18:00 UTC): 0 of 21 members at
00:03 UTC, 20 of 21 at 03:09 UTC. The nightly run started at 02:47 UTC, so on some nights
the first run may be too early for this fallback and the next one fills the session.

**24 Dec 2026, every member.** 1,491 of 1,502 members served by both: all within 0.5% of
Nasdaq.com's close, 1,486 within 0.01%; the other five are half a cent of rounding. Of the 11
left, seven had stopped trading (DV, HLX, HZO, IRDM, ITGR, MKTX, OGN); CFR, IBOC, MOG-A and TXCP have our close and no second source.

**The weekly cross-check** failed in November on former members compared after they
left the index, some under a reused ticker (WOLF, PARA, SPWR). It now stops
where the price audit does, and compares a former member on one share basis (RC,
exactly 10 times apart after a later split). Run from GitHub on 24 Dec it passed:
Nasdaq.com answers its runners too.

## Older spin-off days (25 Dec 2026, TODO B28)

**Result.** S&P 500 member-days against the CRSP-checked dataset, 2,334,243
compared: off by more than 0.5 pt 190 before, 177 now; by more than 2 pts 47 and
37; by more than 5 pts 21 and 14. What is left above 2 pts is mostly method (below),
one-day bad prints (TODO B57) and a few open cases (TODO B56), not to be driven
to zero: the dataset counts the spun-off share's first session in the parent's day.

**International Paper, 7 Dec 2026: yesterday's note was wrong.** Yahoo lists the
1.118 split but never divided the earlier closes by it. The stored 32.73 for 4 Dec
is the price as traded (committed on 5 Dec, before the event). So the 10.71-10.79
"implied" value was computed from an adjustment that had not been made. 1.118 is
right: 32.73 / (32.73 - 0.359357 x 9.62), SMDS's opening price. IP's day is now
+9.5% (a holder of both shares made +7.5%), not -2.1%. Nasdaq.com's 2.3% gap was
the warning and was excused.

A search for splits recorded but not applied missed IP: it looks for a day's
fall as large as the split, and IP's real rise hid it. The nightly sync now
compares Yahoo's pre-event close with the one stored before the event, which
does not depend on the day's move, and warns when a split left it unchanged. It
sees new events only. Its other hits were real falls of about the split's size
(HHH, OUT, TR, CBSH, FHN 2008, HST, ENSG, checked with Nasdaq.com or the dataset
where served; MAC 2009 is not verified), except PARA's 0.1 (TODO B56).

**Corrected.** Factor on the earlier closes, and the move on the day:

| Stock, date | Event | Factor | Yahoo | Now | Value used |
|---|---|---|---|---|---|
| IP 7 Dec 2026 | DS Smith | 0.8944 | -2.1% | +9.5% | first open |
| EXPE 21 Dec 2011 | TripAdvisor | 0.4702 | -51.2% (-24.7% with the false dividend) | +3.9% | when-issued close |
| MDLZ 2 Oct 2012 | Kraft Foods Group | 0.6543 | -34.1% (-0.8% with the false dividend) | +0.7% | when-issued close |
| RTX 3 Apr 2020 | Carrier, Otis | 0.9372 | -7.8% | -1.6% | when-issued closes |
| VTR 18 Aug 2015 | Care Capital | 0.7623 | -23.6% | +0.3% | first close |
| DXC 30 Nov 2015 | CSRA and $10.50 cash | 0.7438 | -20.5% | +6.9% | first close |
| BIIB 2 Feb 2017 | Bioverativ | 0.9216 | -6.2% | +1.8% | first close |
| K 2 Oct 2023 | WK Kellogg | 0.9402 | -11.8% | -6.2% | first close |
| ENSG 1 Oct 2019 | Pennant | 0.9001 | -9.4% | +0.7% | first close |
| LEN 21 Jan 2025 | Millrose | 0.9544 | -2.8% | +1.8% | first close, 5 Feb |
| VTOL 12 Jun 2020 | reverse split, 1 for 3 not 2 | 1.5 | +55.2% | +3.5% | - |
| SSP 8 Dec 2025 | a rights plan booked as a split | 1.33 | +38.2% | +3.9% | - |
| FHN, eight dates 2008-2010 | dividends paid in stock | 0.974-0.987 | | +1.3 to +2.7 pts each | - |
| CBSH 2017, 2019, 2022 | 5% stock dividends | 0.9524 | | +4.7 to +4.9 pts | - |
| TR 2019, 2020 | 3% stock dividends | 0.9709 | | +2.9 to +3.0 pts | - |

| ADEA 3 Oct 2022 | Xperi | 1.2565 | +17.1% | -6.8% | first close |
| ALKS 16 Nov 2023 | Mural Oncology | 0.9840 | -1.4% | +0.2% | first close |
| FLEX 3 Jan 2024 | Nextracker | 0.9653 | +4.0% | +7.7% | listed close |
| SAFE 31 Mar 2023 | Star Holdings, and 0.16 for 1 | 0.5831 | -38.4% | +5.6% | when-issued close |
| CBSH 2010, 2011, 2016 | 5% stock dividends | 0.9524 | | +4.8 to +4.9 pts | - |
| TR 2010, 2011, 2012 | 3% stock dividends | 0.9709 | | +2.9 to +3.0 pts | - |

"First close" days are a holder's: no price from before the date was found. LEN's
is the least certain: Millrose first traded two weeks after the ex-date; its
26.74 of 7 Feb instead of 21.94 would make the day +3.5%.

**Dividend records** are corrected separately (`data/action_corrections.csv`, on
the same terms: a row stops applying once Yahoo's record changes). Added: BF-B's
$4 special of 10 Dec 2012; the stock half of CVI's dividend of 11 Jun 2021 (4.89,
not 2.40). Kept, where the rule above took cash for a second copy of the split:
IRM 26 Sep 2014 (-2.1% to 0.0%), CBSH 28 Nov 2012 (-3.8% to +0.7%), SSP 1 Apr
2015 (-4.3% to -0.2%). Removed as already in the
price: EXPE, MDLZ, DXC. Dividends before a corrected event now scale with the prices.

**Left alone: method only.** HPQ, ITT, NI, XRX, AIV, HWM, J, FBIN, FTV (Vontier),
BWA, BBWI, YUM and others: Yahoo's factor equals the spun-off share's
when-issued close, the store's convention. HBI 4 Mar 2015: ours is right and
the dataset's adjustment is not.

**Effect.** Track record and live book: identical. Today's S&P 500 ranks: IP 450 to
374, 88 others by one place, top 50 the same. Base backtest, 2011 to Nov 2026, 10
bps, by start offset: 13.45% to 13.49%, 13.29% to 13.29%, 12.03% to 12.04%, 12.81%
to 12.81% a year; maximum drawdowns the same.

**Not checked.** The S&P 400 and 600 names have no CRSP-checked dataset: they were
compared with Nasdaq.com over ten years, so events there before 2017 are
unverified. No Tootsie Roll document was read for 2019 and 2020. Several filings were
read as search summaries, not in full.

**Not settled** (25 Dec 2026): ZBH 2022 (at most 0.3 pt), DOV 2018, APD 2016, CUBI 2020: no
when-issued close or value found. EQT 2018 and WPC 2023 look right as stored. IP's dividends: a
refetch without a price restatement would scale one twice (about 0.14 pt); a full restatement
switches our correction off.

## The S&P 500's lists checked against Wikipedia (25 Dec 2026, TODO B31)

Every half-year end from June 2010 to Dec 2019 was compared with the last Wikipedia page
revision before that close (20 dates, 10,059 name-dates after matching renamed tickers).

| | Before | After |
|---|---|---|
| Dates that agree on every name | 4 | 13 |
| Names on one list only | about 80 | 23 |

It found two faults of ours.

1. **A month-old list.** The importer dated each list on the calendar month-end. When that was a
   weekend, the strategy's signal on the Friday still read the month before: 49 of 204 month-ends
   had another list than they should. Lists are now dated on the month's last session. The S&P 400,
   S&P 600 and combined timelines always were.
2. **Two companies under one ticker.** The dataset files Allergan with Actavis (AGN), Chubb with ACE
   (CB) and Johnson Controls with Tyco (JCI), so 2-3 members were missing from 2010 to Aug 2016, and
   the stored prices are the other company's. They are now AGN-201503, CB-201601 and JCI-201609
   (`data/membership_additions.csv`, `data/reused_tickers.csv`), priced from
   github:Johnbrick123/sp500-data since 25 Dec (owner's decision; the repository was public).

The 23 left are changes where the two sources differ by days or weeks (June and Dec 2010, June
2012, 2013 and 2015, Dec 2017). Ours looks right from the index changes as remembered; no S&P
release was read. The other months between the half-years were not compared.

**Effect, S&P 500 backtest, 2011 to Nov 2026, 10 bps, live rules, by start offset:**

| Offset | Before | Lists dated right | With the three companies' prices (the store now) |
|---|---|---|---|
| 0 (month-end) | 13.62% | 13.33% | 13.27% |
| 5 | 13.47% | 13.47% | 13.54% |
| 10 | 12.57% | 12.57% | 12.65% |
| 15 | 12.80% | 12.80% | 12.83% |

Maximum drawdowns are the same. The results in MOMENTUM_PREREG.md were run on the old lists.

**The 2026 record is not restated.** The Feb, May and Oct 2026 lists keep their old dates, because
frozen months never change. With the right ones March would read -5.75% (recorded -6.71%) and April
+13.93% (+13.55%); every other month is the same, and so is the book held now.

**Safehold.** Yahoo's SAFE before 31 Mar 2023 is iStar's history (listed as STAR). The S&P 600 lists
now read STAR on it, and the old Safehold is SAFE-202303, without prices.

## Five more reused tickers in the S&P 500's past (25 Dec 2026, TODO B71)

**The fault.** Found while matching each member to its SEC filer. A ticker's past was priced as the company that
holds it today:

| Member | Months | Priced as | Now |
|---|---|---|---|
| BB&T (BBT) | to Nov 2019 | Berkshire Hills Bancorp | its own history, stored as TFC |
| Ingersoll-Rand plc (IR) | to Feb 2020 | nothing until May 2017, then Gardner Denver | its own history, stored as TT |
| Dow Chemical (DOW) | to Aug 2017 | nothing | its own history, stored as DD |
| DuPont (DD) | to Aug 2017 | Dow Chemical | no price |
| Nicor (GAS), old ProLogis (PLD) | to Nov and May 2011 | AGL Resources, AMB Property | no price |

**Evidence.** The filer numbers beside the tickers in Wikipedia's S&P 500 revision 614647412, and daily returns against
github:Johnbrick123/sp500-data (rows in `data/reused_tickers.csv`). The identity check of B56 missed these: that
dataset files a plain ticker under today's owner too, so both were wrong together. All of its tickers with a date
suffix were compared this time.

**Effect.** 24 engine runs and 128 of stage 10 (MOMENTUM_PREREG.md) before and after: no return moves by more than
0.1 point a year and no verdict against the live rules changes. The S&P 500 book of the live rules: 13.01% a year
before, 13.02% after. January-November 2026 replay to the recorded figures exactly.

**Left open.** DuPont, Nicor and old ProLogis have no licensed price source. The old spells of CEG, DELL, FOX, FOXA,
HWM, Q and SNDK have none either: these members are missing from the backtest, not wrong. Stages 1 to 9 were not rerun.

## Decisions

- **Universe: S&P 1500, one system** (owner, 10 Nov 2026).
- **Storage in git, no object store** (owner). Closed years in
  `data/prices/YYYY.parquet`, closed months of the current year in
  `data/prices/YYYY-MM.parquet`, the current month as one small file per session
  in `data/prices/daily/`. A night's commit therefore adds ~50 KB, not the
  current year's ~7.5 MB (measured: 200 symbols, 2005-2026, zstd, ×7.5).
- **A restated symbol gets its own file** (25 Dec 2026), `data/prices/symbols/SYM.parquet`, which
  supersedes its rows in the shared files up to that file's last session. Rewriting the shared files cost
  about 90 MB an event. Rehearsed on a copy: five symbols, 16-127 KB each, no shared file rewritten, every
  reader equal; a full read takes 3.9 s for 3.7 s.
- **Split-adjusted closes are stored, dividend adjustment is computed** from the
  dividends table on load. Storing Yahoo's dividend-adjusted close would restate
  every year's file on every dividend. A split still restates the symbol's
  history; the sync rewrites that symbol's rows in every file it touches and
  logs it.

## Known limits (not hidden on the site)

- **Survivorship.** Free sources carry only today's members and drop delisted
  tickers. A backtest before point-in-time membership exists is run on today's
  list, which flatters momentum. Membership history accumulates from the first
  snapshot (10 Nov 2026); the 400/600 change logs can extend it back
  (to do), the 500's cannot from Wikipedia.
- **No exchange file.** The US has no free official all-stocks daily file like
  NSE's bhavcopy; closes are checked against Nasdaq.com on a sample, not all.
- **Sector is GICS as Wikipedia transcribes it**, not S&P's own file.

## Share counts around a split (26 Dec 2026)

SanDisk split 8 for 1, trading from 20 Nov 2026. Two faults in `data/market_caps.csv`:

- **19 Nov:** Yahoo restated the price the night before, Nasdaq's count followed a day
  later: 142.3 million shares at $94.39, $13bn for $107bn, for one night.
- **From 20 Nov to 26 Dec:** Nasdaq's count is 1,280,605,566, nine times the old one.
  Evidence: 10-Q filed 30 Oct 2026, 142,289,365 shares on 26 Oct 2026 (SEC company
  facts); 8-K of 29 Oct 2026, eight for one, "seven additional shares" for each held
  (read in a search summary, not the document). Eight times is 1,138,314,920, Yahoo's
  count exactly. The cap read 12.5% too high: $112.0bn, now $99.6bn.

`after_split` in `scripts/sync_market_caps.py` corrects both; replayed on the two real
nights it gives 1,138,314,920 on each. A carried count could also be multiplied twice
when a split was known a night early: fixed. The one other real split since November,
SITM 3 for 1, was right. Caps are shown and sorted on; no rank or holding uses them.
Not checked: Nasdaq's counts for companies that did not split.

RCM, 8 Nov 2022, half its price in a day: real. Third-quarter results with a cut
forecast came out that morning; InvestorPlace had it down over 40% during the day and
STAT about 50% on the week. The closing figure itself has no second source.
