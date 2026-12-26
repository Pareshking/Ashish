# Changelog

## Unreleased: takeovers, and the full audit

- SanDisk's market cap is $99.6bn, not $112.0bn: Nasdaq had counted its 8-for-1 split as nine for one. Share counts are now checked against each split. No rank or holding changes.
- Four stacks of extra filters were rerun on the S&P 500 since 2020; none passes (docs/RESEARCH_FILTERS.md). The live book is unchanged.
- "How many stocks qualify?" on the Dashboard counts the S&P 1500's own members in every past month, no longer every stock with prices here. November's 41% now ranks below 70% of month-ends (68% before); after the weakest quarter the backtest trailed the index by 0.9 points the next month (0.7 before).
- From the month's last close until the trades fill, Actions and the Dashboard say the list is final and name the trading day (this time Mon 4 Jan, on the 31 Dec close), instead of "if today's prices hold" and a rebalance still to come. The list itself is unchanged.
- The extra filters were rerun on the S&P 1500's members of each date: none passes, and the sector-momentum gate, the one that had passed on today's list, is rejected (docs/RESEARCH_FILTERS.md).
- The live rules were tested since 1972 with one part changed at a time. No single filter explains why they trail plain momentum, and the best combination of 1972-1998 led by only half a point a year afterwards, with a much deeper fall (docs/MOMENTUM_PREREG.md, stage 14). The live book is unchanged.
- Portfolio's shadow books gain J6: the tenth of the S&P 500 with the best six-month return, each held six months. It counts from January 2027 and is not traded. The table's headings are shorter, so all its columns fit, and headings over percentages sit over their figures in every table.
- Twenty-one published momentum strategies were tested on every S&P 500 member since 1972. Momentum beat the market by a wide margin until 1998 and by little since; the plainest version (six-month winners held six months) lasted best and beat the live rules in every ten-year window, with a deeper worst fall (docs/MOMENTUM_PREREG.md, stage 13). The live book is unchanged.
- The size-weighted book was tested back to December 1996, on every S&P 500 member of the time. It led the live rules by far less than in the last ten years, trailed the S&P 500 from December 2006 to November 2016, and failed one of the conditions set beforehand (docs/MOMENTUM_PREREG.md, stage 12). The live book is unchanged.
- Portfolio's shadow books show the size-weighted book twice: reset twice a year, as the live book is, and reset every month. The second counts from January 2027. Neither is traded.
- Seventeen published value, quality and earnings strategies were tested on the S&P 500 since 2012, on the figures companies filed with the SEC as they were known on each date; none beats the live rules by the test set beforehand (docs/MOMENTUM_PREREG.md, stage 11). The live book is unchanged.
- Sixteen published long-only strategies and their 136 half-and-half pairs were tested on the S&P 500 since 2011; none beats the live rules by the test set beforehand (docs/MOMENTUM_PREREG.md, stage 10). The live book is unchanged.
- BB&T, Ingersoll-Rand and DuPont were priced as other companies in the S&P 500's past, because each shares a ticker with a newer one. BB&T and Ingersoll-Rand now read their own history, Dow Chemical is no longer missing, and DuPont before September 2017 has no price. Backtests since 2011 move by less than 0.1 point a year; the track record does not move.
- The S&P 500 backtest read a month-old member list in 49 of 204 months: a list dated on a weekend month-end was not in force on the Friday before it. Fixed: the month-end backtest since 2011 returns 13.33% a year, not 13.62%. The frozen 2026 months stay as recorded (with the right lists March would read -5.75% for -6.71%, April +13.93% for +13.55%).
- The old Allergan, Chubb and Johnson Controls were missing from the S&P 500's past, because each shares a ticker with the company that took its name. They are listed again, with their prices: the month-end backtest since 2011 returns 13.27% a year, the other start dates slightly more than before.
- Configuration's indices and score weights no longer change the model book's plan on Actions and the Dashboard, nor its figures on Portfolio.
- "My holdings": the box no longer goes blank and then erases the list on Save; prices may carry thousands commas and keep all their digits; entries may be separated by spaces; what cannot be read is named and nothing is saved over the old list.
- Configuration's Reset moves the sliders too. RRG's Play ends on today's positions, Clear clears, and a tail of 6 covers 6 steps.
- The "Qualified" column is filled on Sectors, Watchlist and the stock page. Winners and Losers list closed trades only, as their counts say.
- Buttons are no longer squeezed on touch screens wider than a phone.
- The highs and lows table shows the traded price, not one lowered by later dividends.
- Ten more wrong days corrected (ADEA, ALKS, CBSH, FLEX, SAFE, TR; 2010-2024), and Safehold is told apart from iStar in the S&P 600. No S&P 500 figure changes.
- A stock whose price an agreed cash takeover holds in place (volatility under 5% a year over 42 sessions) is neither bought nor kept, from the 31 Dec 2026 ranking. Its small steady rise scored as momentum: AES sat in the book until its buyout closed. Today it applies to PTC. Past months are unchanged.
- Portfolio showed another book than Actions and the Dashboard (COST and RVTY where the record holds AES and LH; December +2.05% against +1.89%): since earlier on 25 Dec it replayed the record on today's index members only. All pages now use the same prices.
- From the 31 Dec 2026 ranking, a new stock that would get under 1% of the account (no cash, or no room in its sector) is not bought, and a held stock with a gap of up to five sessions in its prices is judged on its last close instead of being sold. Past months are unchanged.
- AES's last dividend ($0.06369 a share) is counted: December's return to date moves from 1.872% to 1.895%.
- "Recommendation (shadow)", an empty row, is gone from Portfolio. The recorded shadow books stay.
- Actions, Dashboard and Portfolio say what became of a held stock that left the ranking (AES: $15.00 a share in cash, 2 Dec 2026) instead of "Not ranked", and the counts add up. December's return to date moves from 1.886% to 1.872%.
- The Screener's two filters use closes with dividends, as the book does: eight more S&P 500 stocks pass (CINF, FDS, HUBB, LUV, MDT, MLM, UNP, VICI) and PTC no longer does. No rank and no top-40 place changes.
- "At all-time high" uses the highest daily close, not the intraday high: 71 S&P 500 stocks, from 61.
- Stock page on a phone shows its return and drawdown figures again; the chart draws traded prices; chart panes line up by date.
- The market questions, the Breadth and Sectors charts behind them and the Screener's new-high counts kept their first answer for up to an hour, whatever index or prices were chosen. They now follow the data.
- Screener Reset holds. Tables sort negative numbers and dates correctly and work from the keyboard.
- "Industry" reads "Sector" in tables and CSV headers, which is what the data is. Returns say that dividends are included.
- Eight stocks' wrong closes on nine days (2009-2020) corrected.
- The S&P 500 backtest no longer holds two share lines of Discovery at once.
- The nightly job keeps a history Yahoo cuts short, does not store repeated rows after a buyout, checks that held stocks still trade, and one failed step no longer costs the night.

## Unreleased: phones

- Monthly returns (Portfolio, Backtest) and the index table (Breadth) scroll sideways on a phone; the later months were cut off and could not be reached. The series name stays in view.
- Backtest's Calendar years shows its figures on a phone instead of an empty table.
- Configuration no longer slides sideways.
- The Sectors map scrolls with the finger instead of zooming, and its labels are no longer cut off at the edge.
- Month tables on Sectors keep the industry name in view while scrolling.

## Unreleased: figures and labels that were wrong

- Size comparisons set the S&P 400 and 600 (price only) against the S&P 500 with dividends, so even the S&P 500 trailed itself. All carry dividends now, from the funds SPY, IJH and IJR. The S&P 500 also voted twice in "Is the market in an uptrend?".
- Breadth charts counted former members (60% above the 200D EMA in one place, 63% in another); both count the ranked stocks. By Index lists the S&P 500, 400 and 600.
- "The book and the recommendation" named the live book "S&P 500", so its returns read as the index's.
- The header's 740 is the SPY fund's price, not the index (7,431), and is labelled so.
- Price coverage counts the ranked stocks (503/503), not every former member in the file (600/829).
- Actions says when an unranked holding last had a price and why it has no rule. Portfolio no longer lists its industry as a dash.
- Text left over from the Indian site is corrected (index names, universe, benchmark, example symbols, file name).

## Unreleased: ranked among its own index

- Screener ranks are scored among the index's own stocks. 97 former members still trading were scored beside them: 204 of 502 ranks moved, by at most 4 places; the top 20 and top 40 names are unchanged. A halted member stays in the table, and a half-published session is no longer ranked.
- The 10-month rule counts a month on its last trading day, not when the next month opens.
- The 1M and 6M comparisons on Breadth and Sectors open on the same day as the Screener's returns.
- Momentum health is measured on the S&P 1500 as it stood from December 2019 (from the next monthly build), not on every stock in the store.

## Unreleased: older spin-off days

- International Paper: the fall of 2.1% shown for 7 Dec 2026 (DS Smith spin-off) was a rise of 9.5%; Yahoo had not adjusted the earlier prices. Its S&P 500 rank moves from 450 to 374.
- Ten older spin-offs, two wrong splits and thirteen stock dividends corrected (Expedia, Ventas, RTX, Biogen, Kellogg, Lennar and others), and eight dividend records. Track record and live book unchanged; the 2011-2026 base backtest moves by 0.04 points a year at most.
- Paramount's S&P 500 months, February 2022 to July 2025, were ranked on another company's prices (about 100,000 a share). They use Paramount's own; the 2011-2026 base backtest moves by 0.1 points a year at most, and the track record not at all.
- The nightly run names a split that Yahoo records without adjusting the earlier prices.

## Unreleased: every member checked against Nasdaq, four data faults mended

- Wrong all-time highs after a split: SanDisk (SNDK) showed 2,354 against a true 294, SiTime (SITM) 902 against 301. A split now restates the high.
- Three events Yahoo left out of its history made false one-day falls: Aptiv's Versigent spin-off (-10.6% shown; Aptiv without Versigent rose 5.6%), Commerce Bancshares' 5% stock dividend and Skydance's warrant distribution. They are corrected, with evidence, in data/price_corrections.csv; momentum ranks of the three change.
- When Yahoo publishes a session late, the closes come from Nasdaq.com instead of the site waiting a day.
- Sessions missing inside a stock's history (OLN nine, RIG four in November) are asked for again until they arrive.
- Market caps, the price audit and the weekly cross-check reach Nasdaq.com again.
- The index lines and market caps refresh with the data, not up to an hour later.

## Unreleased: market caps move again

- The site showed "Market caps · 16 Dec" while its prices were current to 23 Dec: Nasdaq's screener had stopped answering the nightly job. Market caps now carry the last share counts forward (restated for splits) at the latest close when Nasdaq does not answer, and the run fails if that lasts more than 30 days.
- The market-cap and all-time-high dates follow the data without a restart of the site; before, the first date a running site saw stayed until it restarted.

## Unreleased: the site is kept awake

- A browser visits the site every six hours and wakes it if Streamlit has put it to sleep, so a reader no longer meets the "This app has gone to sleep" page. A visit that cannot wake it opens an issue.

## Unreleased: nightly prices restored

- The nightly price job had failed every night since 10 Nov 2026, so the site's prices stopped at 9 Nov. The all-time-high step crashed on 25 former members that have closing prices only; it now skips rows without a daily high. Two S&P 600 members that stopped trading on 3 Nov (INDV, LXP) are recorded as exceptions with their evidence so the audit passes.

## Unreleased: second shadow and the tranching test

- The browser tab read "Dashboard · Paresh Patel": the title was carried over from the Indian site. It now reads the site's name ("Dashboard · Ashish Patel") on every page.

- Portfolio: a "Shadow books" card shows each shadow (S2, S1 + S2, F2) month by month beside the live book and the S&P 500; replayed months are marked.
- Backtest: a "Rebalance rule" choice, by default the live book's six-monthly rule (winners run to 15%, new buys 5%, reset in March and September) instead of resetting every holding every month; the old rule stays as an option. Over 2011-2026 both returned 13.5% a year.

- A second forward shadow, residual momentum with volatility scaling (S1 + S2), recorded monthly beside the book (data/shadow_s1s2.json); not traded.
- A third forward shadow, the size-weighted book (F2), recorded monthly (data/shadow_f2.json); not traded.
- Four weekly tranches for the live book tested (docs/MOMENTUM_PREREG.md); the live book is unchanged pending the owner's decision.

## Unreleased (PR #3): S&P 500 history and data fixes

- Research: nine published momentum improvements tested, pre-registered, on the point-in-time S&P 500 2011-2026 (docs/MOMENTUM_PREREG.md). One passed narrowly (S2, momentum-volatility scaling into SPY); it is recorded monthly as a shadow beside the book (data/shadow_s2.json), not traded.
- Track record re-struck after the data corrections: Jan-Oct 2026 +27.57% (was +30.77% at first strike).

- Prices for 153 former S&P 500 members Yahoo no longer serves, from the dataset Johnbrick123/sp500-data: 99% of 2010-2019 member-months now priced (85% before).

- Dividends adjust prices by the total-return convention (close + dividend over the previous close); a spin-off Yahoo records as both a split and a dividend is counted once. Corrects, for example, Danaher's Fortive day in July 2016 (+61% before, +3.6% now).
- S&P 500 month-end lists from Dec 2009 from an independent dataset (fja05680/sp500), which also corrects late Wikipedia lists at seven month-ends since 2019, including Dec 2025 (CRH, Carvana, Comfort Systems).

## Unreleased (PR #1): the US Momentum Terminal

- The main book is the S&P 500 (owner, 10 Nov 2026), measured against the S&P 500 with dividends; the S&P 400 and 600 remain selectable in Configuration and synced nightly.

- The strategy and website of the NSE Momentum Terminal (Pareshking/Paresh),
  ported to the S&P 1500 (S&P 500 + 400 + 600), one system.
- Prices from Yahoo Finance, committed to the repository (yearly, monthly and
  daily parquet files), checked nightly by an internal audit and weekly against
  Nasdaq.com's official closes. Membership and GICS sectors from Wikipedia's
  S&P lists; market caps from Nasdaq.com's screener.
- Track record from January 2026; January to October 2026 replayed on
  10 Nov 2026 on today's list, and marked so on the site.
- US settings (owner, 10 Nov 2026): $1M model book, trading cost 10 bps a round
  trip, risk-free rate 4.0%, benchmark the S&P 1500 (SPTM, total return), site
  name "Ashish Patel".
- Removed, as India-specific: FII/DII and NSDL flows, F&O list, results
  calendar, NSE sector indices, Kite upload and basket, CSV order export, the
  Indian financial-year column, rupee and crore formats.
- Research only (owner, 10 Nov 2026): additional momentum filters (frog in the
  pan, 52-week high, residual momentum gate, volatility, market trend and
  absolute momentum, seasonality, short-term reversal, MAX, Clenow's gap and
  trend quality, sector momentum) in `src/engine/filters.py`, wired into
  `run_backtest` as keywords that are off by default (results unchanged), and
  tested by `scripts/research_filters.py`; findings in
  `docs/RESEARCH_FILTERS.md`. No page, record or ranking uses them.
