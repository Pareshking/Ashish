# Momentum improvements: pre-registration (10 Nov 2026)

This document fixes, **before any test is run**, which improvements from the momentum literature
will be tested on the US book, exactly how each one is computed, how it plugs into the book, and
what counts as a pass. Anyone implementing it should not need to make a choice after seeing a
result. Where the paper leaves a choice open, this document makes it and says so ("our choice").

It builds on `docs/RESEARCH_FILTERS.md` (23 variants already tested on today's S&P 1500 list:
one narrow pass, the 12-month sector-momentum buy gate) and `docs/MOMENTUM_EVIDENCE.md`
(post-2000 large-cap momentum is weak: French "Big Hi" minus market +0.55% a year since 2000,
MSCI USA Momentum +0.44% a year live 2014-2025). **The base expectation for any one of these
improvements is a small gain or none.** Published anomaly returns fall 26% out of sample and
58% after publication (McLean & Pontiff 2016), and the strongest factors decay the most.

## Contents

1. The book being improved
2. Data each candidate needs, and checks to run first
3. How every test is run and judged (fixed now)
4. The candidates (30), with sources, rules, fit, evidence, failure modes, computability
5. Not testable with this data
6. Ranking by strength of evidence for US large-cap long-only use
7. **The shortlist (7 tests) and 2 combinations**, fully specified
8. What was not checked

How to read the source tags:

- **[full text]**: I read the method and the numbers in the paper itself (PDF converted to text in
  this session). For working papers the version is named.
- **[abstract]**: I saw only the abstract or a publisher/bibliographic page.
- **[secondary]**: I saw it only in someone else's summary (CXO Advisory, Quantpedia, Alpha
  Architect, a search summary). **Not verified.**
- **[memory]**: from prior knowledge, not checked in this session. **Not verified.**

---

## 1. The book being improved

As given by the owner for this exercise:

- **Universe:** point-in-time S&P 500 members at each signal date.
- **Score:** blend of 1, 3, 6, 9 and 12-month volatility-adjusted returns, weights 10/30/30/20/10,
  winsorised cross-sectional z-scores, no skip month (`src/engine/calendar_momentum.py`; that
  code's own definition of a window's volatility-adjusted return is used wherever this document
  says "vol-adjusted return over a window").
- **Book:** 20 stocks, 5% each, monthly. Signal at the month's last session, fill at the next
  session's close. A holding is kept while it ranks in the top 40.
- **Buy filters:** close above its 50-day EMA; close within 20% of its 52-week high.
- **Caps:** 5% a stock, 40% a GICS sector.
- **Costs:** 10 bps a round trip.

Note: `docs/RESEARCH_FILTERS.md` says the live record adds a six-monthly reset (March and
September) with a 15% hold cap from the 30 Nov 2026 signal. **Primary runs use the configuration
above (no reset).** If the owner wants the reset configuration instead, that must be decided
before the first run and applied to the base and every variant alike.

Already tested and not repeated as is: FIP drop-worse-half (and pool/drop20 forms), 52-week-high
nearness (tighter gate, tie-break), one-factor residual-momentum gate, volatility-target overlay
without leverage (book's own volatility, remainder in cash), Faber 10-month gate, 200-day gate,
12- and 24-month market gates, stock absolute momentum (> 4%), sector-momentum gate (12-month
passed; 6-month failed), Clenow gap and R-squared gates, MAX, short-term reversal (drop the top
10% by 1-month return), same-month seasonality.

---

## 2. Data each candidate needs, and checks to run first

| Input | Where from | Used by | Check before use |
|---|---|---|---|
| Daily adjusted close, high, low, volume, 2008- | price store | all | Volume is split-adjusted the same way as price (Yahoo volume is; confirm on 3 known splits: AAPL 2014 and 2020, NVDA 2024). |
| Point-in-time S&P 500 membership | `data/membership_monthly.csv` | all | Baseline date before the first signal; count of former members with no prices (report it; they are a survivorship leak). |
| GICS sector | store | caps, C2 | Labels are today's; flag it. |
| Market cap today | store | S4 (turnover proxy) | Same date as the close used to back out shares. |
| S&P 500 index level | store | S2, S3, C1 | Price index only, no dividends. |
| **SPY adjusted close** (total return) | same price source as stocks | S2, S3, C1 (the non-momentum sleeve) | If unavailable, use the S&P 500 price index and state that the sleeve is understated by its dividend yield (about 1.3-2% a year times the average sleeve weight). |
| French FF3 monthly (Mkt-RF, SMB, HML, RF) | `F-F_Research_Data_Factors.zip` | S1, C1, C2 | Record the CRSP vintage in the file header (e.g. 202609) and the download date; freeze the file. French revises history. |
| French daily Mkt-RF, RF | `F-F_Research_Data_Factors_daily.zip` | S3 | same |
| French daily momentum (UMD/Mom) | `F-F_Momentum_Factor_daily.zip` | S2, S3, C1 | same |
| French monthly momentum | `F-F_Momentum_Factor.zip` | S3 (estimation) | same |

**Publication lag rule (applies to every French series):** French publishes with a lag of a
month or more. At a signal at the end of month m, only French data through the end of month
**m−1** may be used. This is a departure from the papers (they use data through m) and is our
choice, to keep the backtest real-time. Live use needs the same rule; if month m−1 is not yet
published at the signal date, use the latest published month and log it.

**Sample start:** daily data begin in January 2008, so the first complete monthly stock return is
February 2008 (our assumption; confirm from the store). S1 needs 36 monthly returns ending in m−1,
so its first signal is the end of February 2011 (with data from 2 Jan 2008). **Every variant and
the base are evaluated on the same sessions, from the first fill after the first month-end at
which every shortlisted variant can be computed** (expected: early March 2011).

---

## 3. How every test is run and judged (fixed now)

### 3.1 Runs

- **Primary sample:** first common fill (expected March 2011) to the end of the last complete
  month on the day the tests are run. Write the end date in the results; do not move it.
- **Secondary sample:** January 2020 to the same end date (the owner's earlier preference was no
  backtest before 2020; if the owner wants 2020+ as primary, swap them before the first run).
- **Membership:** point-in-time S&P 500 only. A run on today's list is not a valid result for
  this pre-registration.
- **Rebalance-offset ensemble (against timing luck, see C21):** the base and every variant are run
  four times, with the signal at the session 0, 5, 10 and 15 sessions before the month's last
  session (fill at the next close). The **primary statistic is the mean over the four offsets** of
  the variant-minus-base difference; each offset is also reported. Hoffstein, Faber & Braun (2020)
  measure timing luck of 4.2% a year for a 50-stock quarterly US large-cap momentum book; a
  20-stock monthly book's single-schedule result is a noisy draw.
- **Costs:** 10 bps a round trip on every trade, including trades between the book and the SPY
  sleeve. Sensitivity: 20 bps.
- **Cash** (where any) earns 0; none of the shortlisted variants holds cash.

### 3.2 Statistics

For each variant, against the base on the same sessions:

1. Return a year (CAGR), max drawdown, volatility, Sharpe (excess of French RF), turnover a year,
   tracking error and information ratio against SPY.
2. Halves: the CAGR gap in each half of the primary sample (split at the middle session).
3. Paired block bootstrap: 63-session blocks, 2,000 draws, seed 20261110. 90% range of the CAGR
   gap, the Sharpe gap and the max-drawdown gap; share of draws in which the variant is ahead.

**Primary metric by kind:**

- Selection changes (S1, S4, S6, S7, C2): CAGR gap.
- Exposure overlays (S2, S3, C1): Sharpe gap; CAGR and max drawdown reported beside it. An
  overlay that lowers risk and return proportionally is not an improvement.
- Tranching (S5): it is not expected to raise return. Primary: the dispersion of CAGR across the
  four offsets (timing luck), against the base's dispersion.

### 3.3 Verdicts (fixed now)

- **Pass (candidate for a forward shadow, owner's decision):** all of
  1. ahead on the primary metric in both halves;
  2. ahead in at least 90% of bootstrap draws (stricter than the 80% used before, because nine
     tests are run; with nine roughly independent tests at a one-sided 10% level, about one false
     pass is expected by luck);
  3. ahead on the primary metric at all four offsets, and at 20 bps;
  4. max drawdown no more than 2 pts worse; turnover no more than 15 pts a year higher.
  - S5 passes if the offset dispersion falls by at least a third and the mean CAGR is no more than
    0.5 pt a year lower.
- **Reject:** behind in both halves, or ahead in at most 20% of draws.
- **Inconclusive:** anything else.

### 3.4 Rules against post-hoc choice

- One specification per candidate. **No neighbours are added after a result is seen** (the
  industry_top neighbours in RESEARCH_FILTERS were added after it passed, which contaminated that
  family's walk-forward).
- All nine results are reported, whatever they show.
- A bug fix after a run is allowed only if it is to the specification written here; the fix and
  the before/after figures are both reported.
- Thresholds below are the source's own where it gives one; otherwise one round value, stated.

---

## 4. The candidates

Each entry: source and read status; rule as the source states it; fit to this book; reported
evidence; failure modes; computable or not.

### 4.1 Residual / idiosyncratic momentum

#### C01. Residual momentum, three-factor (Blitz, Huij & Martens 2011)

- **Source:** Blitz, D., Huij, J. & Martens, M. (2011), "Residual Momentum", *Journal of Empirical
  Finance* 18(3), 506-521. Accepted manuscript: https://repub.eur.nl/pub/22252/ResidualMomentum-2011.pdf
  **[full text]**.
- **Rule, as stated:**
  - Each month, for each stock, regress monthly excess returns on the Fama-French three factors:
    r_i,t = α_i + β1 RMRF_t + β2 SMB_t + β3 HML_t + ε_i,t, "over 36-month rolling windows, i.e.,
    over the period from t-36 until t-1". Only stocks with a complete 36-month history are
    included.
  - Score: the sum of residuals over months t-12 to t-2 (12-1M, skipping the latest month),
    "standardized by its standard deviation over the same period". The estimated α is **not**
    included in the residual (the paper explains why: it would import long-term reversal).
  - Deciles, equal-weighted, overlapping holding periods of 1, 3, 6, 12 months.
- **Evidence (US, 1930-2009, long-short, gross):**
  - 1-month holding, top minus bottom decile: total-return momentum 10.26% a year, volatility
    22.68%, Sharpe 0.45; residual momentum 11.20%, 12.49%, **Sharpe 0.90**.
  - Not standardised: 11.88%, 13.28%, Sharpe 0.89 (standardising mainly cuts risk).
  - **Long side only (winner decile, post-ranking):** total-return winners 21.31% a year,
    volatility 29.12%, Sharpe 0.73; residual winners **18.42%**, 24.54%, Sharpe 0.75. For a
    long-only book the gain is **lower volatility at about the same Sharpe, with a lower return**.
  - **Large caps** (the 10% largest stocks): Sharpe 0.36 (total) against 0.60 (residual), long-short.
  - 2000-2009: total-return momentum −8.5% a year, residual +4.7% a year (LS). The 2009 loss of
    total-return momentum came from its negative market beta in the rebound.
- **Fit:** a score blend (S1) or a better-specified gate. The earlier test used one factor
  (SPTM), daily returns and a 756-day beta; the paper uses three factors, monthly returns, 36
  months. Note the Paresh rule that removed systems (the residual-alpha RANKING) stay removed:
  a blend changes the score, which is the owner's decision. If the owner forbids score changes,
  run S1 as a buy gate instead (worse half of the qualified by the residual score not bought),
  specified now as the fallback.
- **Failure modes:** lower long-side return; needs 36 months of history (new members); French
  factors are all-CRSP, value-weighted; publication lag; the 2000s improvement is partly the
  2009 rebound, a single episode.
- **Computable:** yes (monthly returns from daily closes; French FF3 monthly).

#### C02. Idiosyncratic momentum, later evidence (Blitz, Hanauer & Vidojevic 2020)

- **Source:** Blitz, D., Hanauer, M. & Vidojevic, M. (2020), "The idiosyncratic momentum anomaly",
  *International Review of Economics & Finance* 69, 932-957; SSRN 2947044 (2017-2020).
  https://ssrn.com/abstract=2947044 **[secondary]** (CXO Advisory summary, 1 May 2017:
  https://www.cxoadvisory.com/momentum-investing/idiosyncratic-pure-or-residual-momentum-as-a-stock-return-predictor).
- **Rule:** the same as C01: FF3 betas from the prior 36 months; volatility-adjusted sum of
  monthly residuals over 12-1; size-split WML.
- **Evidence (US 1925-2015, LS, gross, secondary):** 1.39% a month against 1.54% for conventional
  momentum; monthly Sharpe 0.48 against 0.25; not explained by conventional momentum; works in
  every non-US region. Per the summary, it **trailed conventional momentum 1940-2000 and weakened
  after the early 2000s**, and took part of the 2009 crash.
- **Fit / computable:** as C01. It is corroboration of C01, not a separate test.

#### C03. Hanauer & Windmüller, "Enhanced Momentum Strategies" (2019 WP; JBF 2023)

- **Source:** Hanauer, M. & Windmüller, S., working paper of 14 Aug 2019,
  http://wp.lancs.ac.uk/mhf2019/files/2019/09/MHF-2019-076-Matthias-Hanauer.pdf **[full text]**;
  published version *Journal of Banking & Finance* 148 (2023) 106712,
  https://ideas.repec.org/a/eee/jbfina/v148y2023ics0378426622002928.html **[abstract]**.
- **Rule (iMOM):** FF3 regression on the past 36 months; cumulative 12-2 residual divided by the
  residuals' standard deviation (their eq. 9); 2×3 size × iMOM sort, NYSE-style 30/70 breakpoints
  on big stocks, value-weighted, monthly.
- **Evidence:** US 1930-2017 (long sample) and 48 countries 1991-2017. All of iMOM, constant
  volatility scaling and dynamic scaling roughly double the Sharpe ratio; US Sharpe 0.95 for
  dynamic (in-sample) scaling and for iMOM; iMOM cuts drawdowns most and gets the highest weight
  in max-Sharpe tests; **"the alpha stemming from volatility-scaling is distinctive from the
  idiosyncratic momentum alpha"**. LS, gross.
- **Caveat:** the **published abstract differs**: it compares only three volatility/dynamic-scaling
  strategies and says "no enhanced momentum strategy emerges as consistently superior". The
  iMOM comparison appears in the working paper only.
- **Fit:** supports S1 and the S1+S2 combination (C1).

#### C04. Market-model residual momentum (Chaves 2016; Gutierrez & Pirinsky 2007)

- **Sources:** Chaves, D. (2016), "Idiosyncratic momentum: U.S. and international evidence",
  *Journal of Investing* 25(2), 64-76 **[abstract/secondary]** (a regression that removes the
  market-beta component). Gutierrez, R. & Pirinsky, C. (2007), "Momentum, reversal, and the
  trading behaviors of institutions", *Journal of Financial Markets* 10(1), 48-75,
  https://ideas.repec.org/a/eee/finmar/v10y2007i1p48-75.html **[abstract only]**; Blitz et al.
  cite it for the standardisation.
- **Fit:** the one-factor version is what was already tested as a gate (inconclusive). Not
  repeated.

### 4.2 Volatility-managed and dynamic momentum

#### C05. Constant-volatility momentum (Barroso & Santa-Clara 2015)

- **Source:** Barroso, P. & Santa-Clara, P. (2015), "Momentum has its moments", *Journal of
  Financial Economics* 116(1), 111-120,
  https://econpapers.repec.org/RePEc:eee:jfinec:v:116:y:2015:i:1:p:111-120 **[abstract]**. The
  formula is from a later paper that restates it (https://repositorio.ucp.pt/bitstreams/be7fa383-f5c7-406b-b753-4ea8e49d5d23/download)
  **[secondary]**; the original was not read.
- **Rule:** monthly variance forecast σ̂² = 21 × Σ_{j=0..125} r²_WML,d−j / 126 (realised variance of
  the past 126 daily WML returns); scaled weight on WML = σ_target / σ̂ with σ_target = 12% a
  year; leverage allowed.
- **Evidence:** "virtually eliminates crashes and nearly doubles the Sharpe ratio" [abstract];
  Sharpe 0.53 → 0.97, 1927-2011 [secondary]. Robust to 1, 3 or 6-month windows (as reported by
  Cederburg et al., below). LS.
- **Fit:** an exposure overlay. The earlier `vol_target` test scaled **the book's own volatility**,
  moved the remainder **to cash**, and targeted the book's median volatility: a different and
  weaker idea (RESEARCH_FILTERS, main-session review point 3). S2 below uses the paper's signal
  (the momentum factor's volatility) and moves the remainder **into SPY**, so it scales the
  momentum bet, not equity exposure.
- **Failure modes:** in a long-only book the crash comes mostly from the short side (Daniel &
  Moskowitz: crashes are "consistently driven by the conditional beta and option-like feature of
  losers"), so less is there to save; a 12% target with a cap of 1 keeps the book partly in SPY
  most of the time (UMD volatility 2010-2026 was 12.8%); costs of moving between book and SPY.
- **Computable:** yes (French daily UMD; SPY).

#### C06. Dynamic momentum (Daniel & Moskowitz 2016)

- **Source:** Daniel, K. & Moskowitz, T. (2016), "Momentum Crashes", *JFE* 122(2), 221-247; NBER
  WP 20439 (2014), https://www.nber.org/system/files/working_papers/w20439/w20439.pdf **[full text,
  working paper]**. Published version not read.
- **Rule, as stated:**
  - Optimal weight on WML: w*_{t−1} = (1/2λ) μ_{t−1} / σ²_{t−1}.
  - μ: fitted value of the regression of monthly WML returns on the interaction I_B,t−1 × σ̂²_m,t−1
    (with a constant), where I_B = 1 if the cumulative past two-year market return is negative,
    and σ̂²_m is the variance of daily market excess returns over the preceding 126 days.
  - σ²: a linear combination of a GJR-GARCH forecast (fitted by maximum likelihood on the full
    sample) and the realised standard deviation of the 126 daily WML returns before the month.
  - λ is chosen so the in-sample annualised volatility is 19%.
- **Evidence:** WML 1927-2013, Sharpe 0.71 static; dynamic "more than doubling its Sharpe ratio",
  and it beats constant-volatility momentum in spanning tests; across markets and asset classes
  combined, Sharpe 1.18. LS, gross. **The parameters are fitted on the full sample (in-sample).**
- **Fit:** an exposure overlay like C05 (S3 below), with the parameters estimated on French data
  1927-2007 and **frozen**, so 2011-2026 is genuinely out of sample.
- **Failure modes:** in-sample design in the paper; panic states are rare (2008-09 is outside
  the 2011+ sample except via its aftermath; 2020 and 2022 had I_B = 0 or briefly 1); the
  mechanism is about losers, which this book does not short.
- **Computable:** yes (French monthly UMD, daily UMD and daily market; SPY).

#### C07. Volatility-managed portfolios (Moreira & Muir 2017)

- **Source:** Moreira, A. & Muir, T. (2017), "Volatility-Managed Portfolios", *Journal of Finance*
  72(4), https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf
  **[full text]**.
- **Rule:** f^σ_{t+1} = (c / σ̂²_t(f)) f_{t+1}, σ̂²_t = realised variance of daily returns in the
  previous month; c set so the managed and unmanaged series have the same unconditional
  standard deviation.
- **Evidence:** momentum factor 1926-2015, alpha of the managed factor on the unmanaged
  **12.51% a year** (s.e. 1.71), the largest of the factors. LS, gross, full-sample c.
- **Fit:** same family as C05. One-month variance is noisier; not tested separately.

#### C08. The critique: Cederburg, O'Doherty, Wang & Yan (2020)

- **Source:** "On the performance of volatility-managed portfolios", *JFE* 138(1), 95-117,
  https://www.lehigh.edu/~xuy219/research/COWY.pdf **[full text]**.
- **Finding:** across 103 strategies, real-time volatility-managed versions "do not systematically
  outperform" (53 better, 50 worse). **Exception:** "Volatility management improves performance
  for every momentum strategy, and five of the nine performance differences are statistically
  significant at the 5% level." Robust to alternative momentum definitions.
- **Related, not read:** Barroso & Detzel (2021), *JFE* 140, 744-767
  (https://econpapers.repec.org/RePEc:eee:jfinec:v:140:y:2021:i:3:p:744-767) **[abstract]**:
  after transaction costs, volatility management of factors other than the market "generally
  produces zero abnormal returns". Momentum-specific cost results not seen. Wang & Yan (2021),
  *JBF* 131, 106198 **[abstract/secondary]**: scaling by downside volatility beats total
  volatility in 89 of 94 anomalies. DeMiguel, Martín-Utrera & Uppal (2024), *JF* 79(6)
  **[abstract only]**: a multifactor version survives costs.
- **Consequence for the shortlist:** volatility management is the one improvement whose
  momentum-specific evidence survives the main out-of-sample critique, but all of it is
  long-short and costs may absorb it. S2 is therefore shortlisted; downside volatility is a
  reported robustness check of S2, not a separate test.

### 4.3 Confirmation from fundamentals or earnings

All need data the store does not have (earnings dates, EPS, analyst forecasts); see section 5.

### 4.4 Time-series and cross-sectional combinations

#### C09. Time-series and dual momentum in individual stocks (Lim, Wang & Yao 2018)

- **Source:** "Time-series momentum in nearly 100 years of stock returns", *JBF* 97, 283-296,
  https://eprints.lancs.ac.uk/id/eprint/128366 **[abstract/secondary]**.
- **Rule:** a stock's own past 12-month return sign; "dual momentum" requires both a positive own
  return and a cross-sectional winner rank. 1.88% a month in the 2016 draft [secondary]; a
  summary says dual stock momentum "does not perform well over the past 15 years or so".
- **Counter-evidence:** Goyal & Jegadeesh (2018, *RFS* 31(5)) [abstract]: the time-series edge is
  "largely due to" its time-varying net long position. Huang et al. (2020, *JFE* 135(3))
  [abstract]: asset-by-asset evidence is weak.
- **Fit:** already tested as `absstock` (inconclusive, rarely binds) and as market gates
  (rejected on return). The 50-day EMA buy filter is already a time-series element. Not repeated.

#### C10. Momentum turning points (Goulding, Harvey & Mazzoleni 2023)

- **Source:** *JFE* 149(3), 378-406, https://econpapers.repec.org/RePEc:eee:jfinec:v:149:y:2023:i:3:p:378-406
  **[abstract/secondary]**.
- **Rule:** blend slow (12-month) and fast (1-month) time-series signals; when they disagree
  (Correction or Rebound states, about 35% of months in US equities 1969-2018) scale to an
  intermediate speed.
- **Fit:** a market-level gate or exposure rule. Market gates were rejected on return in
  2020-26. Not shortlisted.

### 4.5 Factor, industry and intra-industry momentum

#### C11. Factor momentum (Ehsani & Linnainmaa 2022)

- **Source:** "Factor Momentum and the Momentum Factor", *Journal of Finance* 77(3), 1877-1919;
  NBER WP 25551 (Feb 2019), https://www.nber.org/system/files/working_papers/w25551/w25551.pdf
  **[full text, working paper]**.
- **Rule:** time-series factor momentum: long a factor whose return over months t-12 to t-1 is
  positive, short it if negative. "The average factor earns a monthly return of 1 basis point
  following a year of losses and 53 basis points following a positive year." Factor momentum
  spans UMD (UMD alpha 0.01% a month, t = 0.07) and also industry, industry-adjusted,
  intermediate and Sharpe-ratio momentum. Long-only "time-series winners": 5.9% a year, Sharpe
  1.35, 1963-2019 (later version, [secondary]).
- **Fit:** it is a rule for trading factors, not stocks. A stock-level adaptation (tilt toward
  stocks whose FF5 loadings align with factors in positive 12-1 momentum) would be our own
  invention, with no published test. **Not shortlisted.** It does explain why the book's
  score, which is "Sharpe ratio momentum" in their terms, works when it works.
- **Computable:** the factor series yes; the stock adaptation would need 36-month loadings (yes).

#### C12. Industry momentum (Moskowitz & Grinblatt 1999)

- **Source:** "Do Industries Explain Momentum?", *JF* 54(4), 1249-1290,
  https://econpapers.repec.org/RePEc:bla:jfinan:v:54:y:1999:i:4:p:1249-1290 **[abstract]**; the
  construction as restated by Ehsani & Linnainmaa **[full text of E&L]**: 20 industries, ranked
  on prior **six-month** returns, long the top three and short the bottom three.
- **Fit:** already tested on 11 GICS sectors as a buy gate: 12-month top half passed narrowly on
  today's list; the 6-month version (the paper's horizon) failed. The store has GICS sectors,
  not the 20 SIC-based industries, so the paper's own spec cannot be built. **Not re-tested as a
  new candidate;** the 12-month gate enters only as the pre-specified partner in combination C2,
  and its point-in-time rerun is TODO B18's job.

#### C13. Intra-industry / sector-neutral momentum (Cohen & Polk; Asness, Porter & Stevens 2000)

- **Sources:** industry-adjusted momentum (stock return minus its industry's) as restated by
  Ehsani & Linnainmaa **[full text of E&L]**; Ehsani, Harvey & Li (2023), "Is Sector Neutrality
  in Factor Investing a Mistake?", *Financial Analysts Journal* 79(3), 95-117,
  https://people.duke.edu/~charvey/Research/Published_Papers/P165_Is_sector_neutrality.pdf
  **[full text]**.
- **Evidence:** Ehsani, Harvey & Li: "omitting the sector component is more likely to improve the
  long-short factor and degrade the long-only factor"; and "unlike most of the other factors, the
  long-short momentum degrades from sector neutrality".
- **Fit:** a sector-demeaned score would remove the across-sector bet, which is the one part that
  passed (the sector gate). The literature says this hurts long-only momentum. **Not
  shortlisted.**

### 4.6 Quality of the path

#### C14. Frog in the Pan, exact formula (Da, Gurun & Warachka 2014)

- ID = sgn(PRET) × (%neg − %pos), daily returns over months t-12 to t-2; lower is better. Verified
  against the paper in RESEARCH_FILTERS. The code matches. **Already tested; not repeated.** A
  main-session replication on today's list found the opposite sign (smooth minus jumpy winners
  −0.57% a month), probably survivorship; the point-in-time rerun decides it.

#### C15. Consistency of winners (Grinblatt & Moskowitz 2004)

- **Source:** "Predicting stock price movements from past returns: the role of consistency and
  tax-loss selling", *JFE* 71(3), 541-579,
  https://econpapers.repec.org/RePEc:eee:jfinec:v:71:y:2004:i:3:p:541-579 **[abstract]**.
- **Rule [memory, not verified]:** a dummy for a high fraction of positive months (e.g. 8 or more
  of the past 12). It is FIP on monthly returns. **Not shortlisted** (overlaps FIP and the
  risk-adjusted score).

#### C16. Idiosyncratic volatility (Ang, Hodrick, Xing & Zhang 2006; Arena, Haggard & Yan 2008)

- **Sources:** Ang et al., *JF* 61(1) [memory]: IVOL = standard deviation of daily FF3 residuals
  over the past month; the highest-IVOL quintile earns low returns. Arena, Haggard & Yan (2008),
  "Price momentum and idiosyncratic volatility", *Financial Review* 43(2), 159-190,
  https://econpapers.repec.org/RePEc:bla:finrev:v:43:y:2008:i:2:p:159-190 **[abstract]**:
  **momentum returns are higher among high-IVOL stocks**; McLean (2010) finds no relation
  [secondary].
- **Fit:** a gate that drops high-IVOL winners would remove the names where momentum is
  strongest, per Arena et al. A total-volatility version (`vol_drop20`) was rejected at −6.4 pts.
  **Not shortlisted.**

#### C17. Acceleration (Chen, Yu & Wang 2017)

- **Source:** Chen, L.-W., Yu, H.-Y. & Wang, W.-K. (2017), "Evolution of Historical Prices in
  Momentum Investing", SSRN 3009059 (working paper) **[secondary]** (CXO Advisory, 22 Aug 2017:
  https://www.cxoadvisory.com/momentum-investing/acceleration-stock-momentum-strategy/).
- **Rule:** fit a quadratic in time to each stock's daily prices over the past 12 months; the
  coefficient on the squared term is the acceleration; within past-return quintiles, buy
  accelerating winners. One-month skip, six-month overlapping holding, value-weighted.
- **Evidence:** US stocks above $5, 1962-2014, LS, gross: 0.95% a month (Sharpe 0.17) against
  0.63% (0.12) for conventional momentum. A summary notes acceleration and deceleration are
  similar at 1-2-month holding periods. Exact regression form (normalisation of price, scaling of
  time) not stated in what I saw.
- **Fit:** a relative gate or tie-break. **Not shortlisted:** working paper only, gross,
  all-cap, unverified form, and the book's 1- and 3-month windows already reward recent
  strength.

#### C18. Moving-average distance (Avramov, Kaplanski & Subrahmanyam)

- **Source:** "Stock Return Predictability: New Evidence from Moving Averages of Prices and Firm
  Fundamentals", SSRN 3111334 (2018 version),
  https://anderson-review.ucla.edu/wp-content/uploads/2021/03/Avramov-Kaplanski-Subra_2018_SSRN-id3111334.pdf
  **[full text, working paper]**; published as "Moving average distance as a predictor of equity
  returns", *Review of Financial Economics* 39(2) (2021) **[abstract]**.
- **Rule:** MAD = MA(21) / MA(200), moving averages of split- and dividend-adjusted daily prices;
  robust to MA(250) and to short averages of 5-35 days. Deciles; next-month returns.
- **Evidence (US NYSE/AMEX/NASDAQ, price ≥ $5, June 1977-2018, LS):** next-month return rises to
  1.92% for the top decile; predictive power "goes well beyond momentum, the 52-week high,
  profitability"; in 2001-2015 momentum, the 52-week high and the trend factor "all disappear"
  (t = 0.70, −1.26, 0.45) while MAD stays significant (t = 2.80); "robust in the long-leg of the
  trade in recent years"; survives value weighting (VW alphas about 9% a year [secondary]) and
  reasonable costs.
- **Fit:** a relative buy gate (S7). It is related to, but not the same as, the 50-day EMA gate:
  the EMA gate is binary on one average; MAD ranks the distance between a fast and a slow average.
- **Failure modes:** all-cap sample; large-cap-only results not seen; MAD and the book's 6-12
  month windows overlap; published in a lower-tier journal.
- **Computable:** yes.

#### C19. Trend factor (Han, Zhou & Zhu 2016)

- **Source:** "A trend factor: Any economic gains from using information over investment
  horizons?", *JFE* 122(2), 352-375,
  https://econpapers.repec.org/RePEc:eee:jfinec:v:122:y:2016:i:2:p:352-375 **[abstract]**.
- **Rule [secondary]:** monthly cross-sectional regressions of returns on normalised moving
  averages of 3 to several hundred days; the forecast is the average of past coefficients times
  current averages. It is a **ranking**, and the MAD paper finds it insignificant in 2001-2015.
  **Not shortlisted.**

### 4.7 Horizon

#### C20. Intermediate-horizon momentum, the "echo" (Novy-Marx 2012; Goyal & Wahal 2015)

- **Sources:** Novy-Marx, R. (2012), "Is momentum really momentum?", *JFE* 103(3), 429-453,
  https://econpapers.repec.org/RePEc:eee:jfinec:v:103:y:2012:i:3:p:429-453 **[abstract]**:
  "Momentum is primarily driven by firms' performance 12 to seven months prior to portfolio
  formation"; recent (6-2) performance is "less profitable than" intermediate, especially among
  the largest, most liquid stocks. Goyal, A. & Wahal, S. (2015), "Is Momentum an Echo?", *JFQA*
  50(6), 1237-1267 **[abstract]**: a US echo exists, but "Any echo in the United States appears to
  be driven largely by a carryover of short-term reversals from month −2", and there is no robust
  echo in 37 other countries.
- **Fit:** a change of the score's horizon weights (S6). In the live score the 9- and 12-month
  windows carry 30% and are cumulative from today, so months 7-12 enter only diluted.
- **Failure modes:** contested; Goyal & Wahal's explanation (month −2 reversal) is weak in
  large caps (see C22), which, if anything, favours Novy-Marx for this universe; Paresh's lookback
  study found weight changes unreliable.
- **Computable:** yes.

#### C22. The skip month in large caps (Medhat & Schmeling 2022, as evidence)

- **Source:** Medhat, M. & Schmeling, M. (2022), "Short-term Momentum", *Review of Financial
  Studies* 35(3), 1480-1526; accepted version
  https://openaccess.city.ac.uk/id/eprint/31278/1/MS_short_term_mom_v27.pdf **[full text]**.
- **Evidence on the skip month:** among the **500 largest stocks**, the short-term reversal
  strategy within low-turnover stocks earns "just −2 basis points per month"; reversal is a
  microcap effect (−2.04% a month among microcaps, −0.74% among megacaps in the quintile sort).
- **Consequence:** the literature does **not** support adding a skip month to this book.
  Consistent with the rejected `str_drop10` (−5.3 pts a year). No test.

#### C23. Short-term momentum in high-turnover stocks (Medhat & Schmeling 2022)

- **Source:** as C22 **[full text]**.
- **Rule, as stated:** share turnover TO_1,0 = last month's trading volume / shares outstanding.
  Main test: conditional decile sorts on last month's return r_1,0 and then TO_1,0 (NYSE
  breakpoints), value-weighted, monthly. STMOM = winners minus losers within the highest-turnover
  decile: **+1.37% a month (t = 4.74)**, July 1963-December 2018. **Largest-500 version:**
  independent 2×2 sorts at the 250th rank on r_1,0 and on TO_1,0, value-weighted: STMOM (long
  high-return/high-turnover, short low-return/high-turnover) **0.42% a month, t = 4.91**. It
  persists for 12 months, is strongest among megacaps (0.53% a month, t = 2.53), survives
  conservative costs, and has been consistently positive except 1975-79.
- **Fit:** a buy gate (S4): do not buy a name in the low-return/high-turnover cell, which the
  paper finds keeps losing. It conditions the book's 1-month information on turnover instead of
  removing it.
- **Failure modes:** sample ends 2018; **turnover needs shares outstanding history, which the store
  does not have** (proxy below); a 2×2 median split is coarse; value-weighting in the paper,
  equal weight here.
- **Computable:** with a proxy only: shares_i = today's market cap / today's close (split-adjusted,
  constant through time). Buybacks and issuance make this wrong in early years (e.g. a company
  that has retired 40% of its shares since 2013 has its early turnover understated by about 40%).
  A median split across 500 names is partly robust to that, but the result is a lead, not a
  replication.

#### C24. Volume (Lee & Swaminathan 2000)

- *JF* 55(5), 2017-2069 **[abstract, from RESEARCH_FILTERS]**: low-volume winners continue
  longer. Needs turnover (proxy only, as C23); sample 1965-1995. **Not shortlisted**: C23 is the
  newer, large-cap-specific use of the same variable.

### 4.8 Portfolio construction

#### C21. Rebalance timing luck and tranching (Hoffstein, Faber & Braun 2020)

- **Source:** Hoffstein, C., Faber, N. & Braun, S. (2020), "Rebalance Timing Luck: The (Dumb)
  Luck of Smart Beta", https://new.epsilontheory.com/download/43455 **[full text]**; Newfound blog
  https://blog.thinknewfound.com/2019/11/the-dumb-timing-luck-of-smart-beta/ [secondary].
- **Rule:** build sub-indexes identical except for rebalance date; the "RTL-neutral" benchmark
  holds them in equal weight ("overlapping portfolios", "tranching"; Blitz et al. 2010, proved
  optimal by Hoffstein et al. 2019). RTL = annualised volatility of a sub-index's monthly returns
  minus the benchmark's. Analytic form L ≈ (T/f)·S/2 (turnover T, frequency f, long-short
  volatility of held vs not held S).
- **Evidence (US large caps 2000-2019, gross):** momentum (12-1) RTL, annual/semi-annual/quarterly
  rebalance: **50 stocks 7.44% / 5.92% / 4.16%**; 100 stocks 5.18% / 4.38% / 2.74%; 400 stocks
  1.03% / 0.88% / 0.74%. A replication of the S&P 500 Momentum index showed up to 4.5 pts of
  dispersion across schedules. RTL rises with concentration and turnover and falls with
  rebalance frequency.
- **Fit:** construction (S5): four tranches, offset by a week. Also used as **method**: every test
  in this document is run at four offsets (section 3.1).
- **Failure modes:** no expected gain in return; four trade dates a month; per-tranche costs if not
  netted.
- **Computable:** yes.

#### C25. Number of holdings and concentration

- **Sources:** Alpha Architect, "How many stocks should be in your portfolio?" (FactSet data
  1992-Mar 2025, hypothetical) [secondary]: fewer stocks raised factor returns; 50-100 suggested
  as the balance; the firm sells concentrated products. Hoffstein et al. (C21): concentration
  raises timing luck. No peer-reviewed large-cap long-only study of 20 vs 50 names was found.
- **Fit:** the owner's framework fixes 20 names. **Not shortlisted**; the four-offset protocol
  addresses the noise that concentration adds.

#### C26. Holding buffer (Novy-Marx & Velikov 2016)

- *RFS* 29(1) **[full text, per MOMENTUM_EVIDENCE]**: the buy/hold spread is "the most effective
  cost mitigation technique". The book already has it (buy in the top 20 qualified, keep in the
  top 40). Changing 40 is parameter tuning; **not shortlisted.**

#### C27. Rebalance frequency (Gray & Vogel's quarterly "smart" dates)

- From RESEARCH_FILTERS **[abstract/secondary]**: quarterly at the end of Feb/May/Aug/Nov, CAGR
  15.97% vs 15.06%, 1927-2014. Hoffstein et al. found no statistically significant schedule effect
  for momentum. The framework is monthly. **Not shortlisted.**

#### C28. Weighting: inverse volatility, score, equal

- **Sources:** du Plessis, J. & Hallerbach, W. (2017), "Volatility weighting applied to momentum
  strategies", *Journal of Alternative Investments* 19(3), 40-58 **[abstract]**: volatility
  weighting raises the Sharpe of momentum (US industry portfolios) through a timing and a
  stabilising effect. AQR's live funds weight by size and signal (Israel et al. 2021, per
  MOMENTUM_EVIDENCE).
- **Fit:** with 20 names and a 5% cap, any unequal weighting either breaches the cap or leaves
  cash. Feasible only with more names, which the framework fixes. Market-cap weighting needs
  historical caps (not in the store). **Not shortlisted.**

#### C29. Sector caps and neutrality

- See C13. The 40% cap stays as is.

### 4.9 Other recent (2018-2026) work seen

#### C30. Enhanced short-term signals (Blitz et al., Robeco 2022-2023)

- Robeco, "Beyond Fama-French: alpha from short-term signals" (2022) and the 2023 "Reversing the
  trend of short-term reversal" (Blitz, van der Grient, Honarvar) **[secondary, Robeco pages]**:
  short-term signals have gross alphas above 6% a year but net below −2% at 25 bps a trip;
  enhanced reversal needs short-term industry and factor momentum. High turnover; contradicts
  C22 for large caps. **Not shortlisted.**

No 2018-2026 SSRN paper was found that reports an out-of-sample improvement of **long-only US
large-cap** momentum specifically. The most recent directly relevant evidence is Medhat &
Schmeling (RFS 2022, largest-500 sorts to 2018), Cederburg et al. (JFE 2020) and Hanauer &
Windmüller (JBF 2023). Searches of SSRN pages themselves returned HTTP 403; the search was made
through search engines and the authors' or journals' pages.

---

## 5. Not testable with this data

| Idea | Source | Needs |
|---|---|---|
| Earnings momentum (SUE), earnings announcement returns | Chan, Jegadeesh & Lakonishok (1996, *JF* 51) [memory]; Novy-Marx (2015, NBER, "Fundamentally, momentum is fundamental momentum") [secondary] | EPS history, announcement dates |
| Analyst revisions | Chan et al. (1996) [memory] | analyst forecasts |
| AQR's 60/20/20 price/earnings/residual blend | Israel, Moskowitz, Ross & Serban (2021) [full text, per MOMENTUM_EVIDENCE] | earnings momentum (the residual part is S1) |
| Twin / fundamental momentum | Huang, Zhang, Zhou & Zhu [memory] | fundamentals |
| Fundamental anchoring (PDI) | Avramov et al. (C18) | quarterly accounting items |
| Overnight vs intraday momentum | Lou, Polk & Skouras (2019, *JFE*) [memory] | opening prices (the store has close, high, low, volume, no open) |
| IPCA momentum and reversal | Kelly, Moskowitz & Pruitt (2021, *JFE*) [memory] | firm characteristics |
| Size-conditioned momentum, value-weighting | many | historical market caps |
| Institutional ownership, short interest, news-based momentum | various | not in store |
| Exact turnover (C23, C24) | Medhat & Schmeling; Lee & Swaminathan | shares outstanding history (proxy only) |
| Moskowitz & Grinblatt's 20 industries | C12 | SIC codes |

A price-only "earnings-day" proxy (days of abnormal volume and a large move) is possible, but it
is our own construction and not any paper's rule; it is not proposed.

---

## 6. Ranking by strength of evidence for US large-cap long-only use

Grades: **A** = peer-reviewed, several independent studies, large-cap or long-side evidence, and
out-of-sample survival. **B** = peer-reviewed and large-cap evidence, but long-short only or a
single study. **C** = one study, all-cap or working paper. **D** = contradicted, already tested, or
not applicable to a 20-stock long-only book.

| Rank | Candidate | Grade | Why |
|---|---|---|---|
| 1 | C01-C03 Residual momentum, FF3/36m/12-2 standardised | **B+** | Peer-reviewed, replicated (BHV, H&W, international), large-cap LS Sharpe 0.36→0.60; AQR uses it live (20%). Against: winner-decile return lower (18.4 vs 21.3%), Sharpe gain on the long side small (0.73→0.75); weakened after the early 2000s (BHV, secondary). |
| 2 | C05/C08 Constant-volatility scaling | **B** | The one improvement that survives Cederburg's out-of-sample critique, for all nine momentum strategies. Against: LS only; crashes come from the short side; Barroso & Detzel: zero after costs for non-market factors. |
| 3 | C23 Short-term momentum (high turnover) | **B** | RFS 2022, strongest in the largest 500 (t = 4.91), survives costs. Against: one study, ends 2018, turnover proxy only. |
| 4 | C21 Tranching | **B** (for what it claims) | Not a return claim; strong evidence that a single schedule is noisy for concentrated momentum. |
| 5 | C06 Dynamic momentum | **B−** | JFE, 4 markets and 5 asset classes. Against: in-sample parameters, mechanism is about losers. |
| 6 | C18 MAD | **C+** | Survives 2001-2015 when momentum does not; long leg robust; VW. Against: all-cap, lower-tier journal, overlaps EMA gate. |
| 7 | C20 Intermediate horizon (12-7) | **C** | JFE, says strongest in large caps; contested by Goyal & Wahal (US echo = month-2 reversal carryover; no echo abroad). |
| 8 | C17 Acceleration | C− | Working paper, gross, all-cap. |
| 9 | C11 Factor momentum | C− (for this use) | Strong for factors; no stock-level rule. |
| 10 | C07 Moreira-Muir | (in 2) | Same family as C05, noisier window. |
| 11 | C24 Volume | C− | Older sample; proxy. |
| 12 | C12 Industry momentum | B for LS; here D as a new test | Already tested; enters C2 only. |
| 13 | C19 Trend factor | D | A ranking; insignificant 2001-2015. |
| 14 | C10 Turning points | D here | Market gate; gates rejected on return. |
| 15 | C09 TS/dual momentum | D | Tested; edge is net exposure. |
| 16 | C13 Sector neutrality | D | Degrades long-only and momentum (EHL 2023). |
| 17 | C16 IVOL filter | D | Momentum stronger in high IVOL; vol gate rejected. |
| 18 | C14/C15 FIP, consistency | D (as new) | Tested; awaiting point-in-time rerun. |
| 19 | C22 Skip month | evidence against adding one | Large-cap reversal ≈ 0. |
| 20 | C25-C29 Concentration, buffer, frequency, weighting, sector caps | D | Fixed by the framework, infeasible under the cap, or parameter tuning. |
| 21 | C30 Short-term signals | D | Net negative after costs. |

---

## 7. Shortlist and combinations

Seven tests and two combinations. Everything not listed here is out. Each specification below is
complete; where it says "as base" the base book's rule is unchanged.

Notation: m = the month whose last session (shifted by the offset in 3.1) is the signal date;
"month t" in a paper corresponds to month m+1 (the holding month). French data are used through
month m−1 only (section 2).

### S1. Residual momentum blended into the score (C01-C03)

- **Monthly stock returns:** r_i,k = close at the last session of month k / close at the last
  session of month k−1 − 1, adjusted closes. Excess return: minus French RF_k.
- **Betas:** for each stock that is an S&P 500 member at the signal date, OLS of excess returns on
  Mkt-RF, SMB, HML (French monthly) over the **36 months m−36 … m−1**, with an intercept.
  (The paper uses t−36 … t−1 = m−35 … m; shifted by one month for the publication lag. Our choice.)
  Require all 36 monthly returns; otherwise the stock's residual score is set to 0 after
  standardisation (neutral). (The paper excludes such stocks; our choice, so the universe is the
  same as the base.)
- **Residuals:** e_i,k = r_i,k − RF_k − (β1 MktRF_k + β2 SMB_k + β3 HML_k), **intercept excluded**,
  for the 11 months k = m−11 … m−1 (the paper's t−12 … t−2; here the skip of the paper's month
  t−1 = m is forced by the lag, so the paper's skip is kept exactly).
- **Residual score:** RES_i = Σ_{k=m−11}^{m−1} e_i,k / sqrt( Σ_{k=m−11}^{m−1} (e_i,k − ē_i)² ),
  ē_i = mean of those 11 residuals (Hanauer & Windmüller eq. 9).
- **Blend:** z(·) = cross-sectional z-score over the day's members, winsorised the same way as the
  live score's components. New score = **0.75 × z(base score) + 0.25 × z(RES)**. The 3:1 ratio
  is AQR's live funds' price:residual ratio (60:20). Everything after the score (filters, top
  20, keep top 40, caps) as base.
- **Fallback if the owner rules out score changes:** buy gate, the worse half of the qualified
  not-held names by RES are not bought (`research_drop` 0.5, `research_gate_on` "buy"). Run one or
  the other, decided by the owner before the run.
- **Expected:** lower volatility and tracking error; return gain uncertain (winner-decile return
  was lower in the paper).

### S2. Momentum-volatility scaling of the active bet (C05, C08)

- **Signal:** French daily UMD returns u_d. σ̂_m = sqrt( 252 × (1/126) × Σ u_d² ), over the 126
  sessions ending at the last session of month **m−1** (lag rule). This is Barroso &
  Santa-Clara's realised variance, annualised.
- **Weight on the momentum book:** w_m = min(1, 0.12 / σ̂_m). 12% is the paper's target. Cap 1:
  no leverage.
- **Remainder:** 1 − w_m in SPY (total return). The book itself is built exactly as base at full
  size and then scaled by w_m.
- **Trades and costs:** at each fill the split between book and SPY is reset; cost 10 bps round
  trip on |w_m − w_{m−1}| plus the book's own trades scaled by w_m.
- **Reported robustness (not a separate verdict):** the same with downside variance (only u_d < 0
  in the sum, × 2) per Wang & Yan.

### S3. Daniel-Moskowitz dynamic weight on the active bet, parameters frozen (C06)

- **Estimation (once, before the test, on French data January 1927 to December 2007):**
  - I_B,k = 1 if the cumulative market return (Mkt-RF + RF, compounded) over months k−23 … k is
    negative.
  - σ²_mkt,k = variance of daily Mkt-RF over the 126 sessions ending at the end of month k.
  - Regress monthly UMD_{k+1} on a constant and I_B,k × σ²_mkt,k (OLS): UMD_{k+1} = γ0 + γ1 I_B,k σ²_mkt,k + e.
  - σ²_UMD,k = realised variance of daily UMD over the 126 sessions ending at month k, in monthly
    units (× 21). (The paper adds a GJR-GARCH forecast; dropped here, our choice, to avoid fitting
    a GARCH.)
  - raw_k = (γ0 + γ1 I_B,k σ²_mkt,k) / σ²_UMD,k; κ = 1 / median(raw_k) over 1927-2007.
  - Write γ0, γ1, κ into the results before the first test run.
- **Application:** at signal month m, using French data through m−1 (I_B and the variances
  computed with k = m−1): w_m = min(1, max(0, κ × raw_{m−1})). Remainder in SPY, costs as S2.
- **Expected:** w = 1 most months, cut only in volatile bear states.

### S4. Short-term momentum buy gate (C23)

- **Turnover proxy:** shares_i = market cap today / adjusted close today. TO_i,m = Σ volume over the
  sessions of month m / shares_i.
- **Sort:** among the day's S&P 500 members, independently rank on r_i,m (month m's return) and
  on TO_i,m; split each at the median (the paper's largest-500 2×2 at the 250th rank).
- **Gate:** a not-held name in the **low-return, high-turnover** cell may not be bought
  (`research_gate_on` "buy"). Holdings unaffected.
- **Before running:** check the proxy on two names with large buybacks and two with large issuance;
  report how often the cell assignment would change if shares were 30% higher in 2011.

### S5. Four tranches (C21)

- Capital split into four equal sub-books. Sub-book j (j = 0, 1, 2, 3) runs the full base rules
  with its signal 5j sessions before each month's last session, filled at the next close.
- Caps (5% a stock, 40% a sector) applied within each sub-book, so the total respects them.
- Costs charged per sub-book on its own trades (conservative; no netting).
- No rebalancing between sub-books.
- Primary metric: CAGR dispersion across the four single-schedule base runs against the
  tranched book's return (section 3.3); return and drawdown reported.

### S6. Intermediate horizon (C20)

- Replace the 9-month (20%) and 12-month (10%) windows with one window of 30%: the vol-adjusted
  return over **months m−11 … m−6** (close at the end of month m−12 to close at the end of month
  m−6; the paper's t−12 … t−7). Other windows unchanged: 1M 10%, 3M 30%, 6M 30%, 12-7 30%.
- Winsorisation and z-scoring as the live score.

### S7. Moving-average distance buy gate (C18)

- MAD_i = mean of the last 21 adjusted closes / mean of the last 200 adjusted closes, at the
  signal session. Require 200 sessions of history; otherwise the name passes.
- Relative buy gate: of the qualified not-held names, the 20% with the lowest MAD are not bought
  (`research_values` = MAD, `research_drop` 0.2, `research_gate_on` "buy"). 20% is one round
  value (the paper uses deciles; our choice, matching the earlier drop-20 tests).

### Combinations (pre-specified, at most two)

- **C1 = S1 + S2:** the residual-blended score book, scaled by S2's weight with the remainder in
  SPY. Why: Hanauer & Windmüller (2019 WP) find the volatility-scaling alpha "distinctive from the
  idiosyncratic momentum alpha", so the two should add. Judged as an overlay (Sharpe), against
  the base and against S1 alone.
- **C2 = S1 + the 12-month sector-momentum buy gate** exactly as `industry_top` in
  RESEARCH_FILTERS (only names whose GICS sector is in the stronger half of the 11 by equal-weight
  12-month return). Why: residual momentum removes factor bets within the stock ranking; sector
  momentum is the across-sector component that Ehsani, Harvey & Li show should be kept in a
  long-only book; and it is the one prior pass. Judged on CAGR.

### Why this shortlist

- It takes the two families with the best out-of-sample evidence for momentum specifically
  (residual momentum; volatility management) and tests them in the form the papers use (three
  factors, 36 months; the factor's own volatility), not the simplified forms already tested.
- It adds one large-cap-specific recent result (short-term momentum, RFS 2022) that conditions
  the 1-month information the book already uses instead of removing it.
- It treats timing luck as both a candidate and a method, because a 20-stock monthly book's
  backtest differences of 1-3 pts a year are within its likely timing-luck range.
- MAD and the 12-7 horizon are the two price-only signals with peer-reviewed evidence that
  survived 2001-2015 (MAD) or that the source says is strongest among the largest stocks (12-7).
- Left out deliberately: anything already tested in substance, anything the literature says hurts
  long-only momentum (sector neutrality, IVOL filters, skip month), working papers alone
  (acceleration), and construction changes the framework fixes (number of names, weighting).

---

## 8. What was not checked

- **Read in full in this session:** Blitz, Huij & Martens (accepted manuscript); Daniel &
  Moskowitz (NBER WP 20439, not the JFE version); Moreira & Muir (published); Cederburg et al.
  (published); Ehsani & Linnainmaa (NBER WP 25551, not the JF version); Hanauer & Windmüller
  (2019 WP, not the JBF version, whose abstract differs); Hoffstein, Faber & Braun (2020);
  Medhat & Schmeling (accepted version); Avramov, Kaplanski & Subrahmanyam (2018 SSRN version,
  not the RFE version); Ehsani, Harvey & Li (FAJ 2023).
- **Abstract or secondary only:** Barroso & Santa-Clara (formula from a citing paper), Blitz,
  Hanauer & Vidojevic, Barroso & Detzel, Wang & Yan, DeMiguel et al., Moskowitz & Grinblatt,
  Novy-Marx, Goyal & Wahal, Lim, Wang & Yao, Goulding et al., Chen, Yu & Wang, Han, Zhou & Zhu,
  Grinblatt & Moskowitz, Arena et al., Chaves, Gutierrez & Pirinsky, du Plessis & Hallerbach,
  Alpha Architect's concentration study, Robeco's short-term-signal pages.
- **From memory:** Ang et al. (2006) IVOL definition; Grinblatt & Moskowitz's 8-of-12 rule; Lou,
  Polk & Skouras; Kelly, Moskowitz & Pruitt; Chan, Jegadeesh & Lakonishok; Huang et al. twin
  momentum.
- **SSRN** returned HTTP 403 to direct fetches; no SSRN PDF was read.
- **Not established:** any published test of these ideas in a 20-stock, equal-weight, long-only
  S&P 500 book; large-cap-only results for MAD and acceleration; momentum-specific after-cost
  results for volatility management (Barroso & Detzel); whether the store's volume is
  split-adjusted (check in section 2); whether SPY total-return prices are in the store.
- **Departures from the papers, all fixed above:** the one-month French publication lag (S1-S3);
  neutral residual score for short histories (S1); realised-variance-only volatility forecast and
  frozen 1927-2007 parameters (S3); no leverage and SPY instead of a short leg (S2, S3); turnover
  proxy from today's shares (S4); a 20% drop instead of deciles (S7); median splits on S&P 500
  members instead of the paper's 500 largest (S4).


---

## Results (10 Nov 2026)

### Fixed before the first run

Written here before any backtest of this study was run (scripts/research_prereg.py).

- **S3 parameters** (French data, vintage 202609, downloaded 10 Nov 2026; regression on months
  k = Jun 1928 to Nov 2007, 954 months, the first k with 24 months of market returns and 126 daily
  sessions of UMD): **γ0 = 0.008863, γ1 = −35.207, κ = 0.054452** (κ = 1/median(raw_k) over 955
  months; by construction w < 1 in half of the months of 1927-2007).
- **Interpretation choices** (the spec left these open; each is the reading closest to the paper
  that the book's mechanics allow):
  - Base keywords: live_kwargs() (TRACK_RECORD_CONFIG) with members_only_scoring_from, ema_warmup_from, hold_cap, hold_cap_from, buy_size and weight_reset_months set to None (all forward-dated to the 30 Nov 2026 signal, so off in the sample either way). The composite is therefore z-scored over every column with a price (all ever-members loaded), as the record does before 30 Nov 2026; membership restricts who may be held.
  - Offsets: the signal is the session 0/5/10/15 sessions before each calendar month's last session (run_backtest signal_offset). 'Month m' is the calendar month holding the signal.
  - Common start: m0 = the first month at which S1 has 36 monthly returns ending m-1 (and the membership covers the signal). Every run starts with its own offset's signal in m0; all are evaluated on the sessions after the offset-0 fill of m0 (the latest first fill) to the last session of the last complete month.
  - Secondary sample: the same runs, sessions from 1 Jan 2020 (state carried from 2011, not a fresh start).
  - S1: monthly returns are calendar month-end to month-end at every offset (they must line up with French's months); RES is computed over every stock, then z-scored over the day's members; RES of a member without 36 returns is 0 after standardisation. z(base) is the winsorised z of the composite over the day's members with a score.
  - S4 and S6 under an offset: 'the end of month k' is the session the offset shifts it to (offset o: o sessions before month k's last session), so each offset is a pure time shift. S4's month-m return is the close at the signal over the close at the previous shifted month end; its volume is summed over the sessions after that to the signal. S6's 12-7 window runs from the shifted end of m-12 to the shifted end of m-6; its opening and closing prices use the 5-session stale-anchor rule.
  - S4: shares = market cap in data/market_caps.csv / the store's adjusted close on that file's AsOf date; a member with no market cap (most former members) has no turnover, is left out of the sort and passes. Median splits: low return = below the members' median, high turnover = above it.
  - S7 and the S1-fallback wording: the engine keywords named by the spec are used (research_drop over all the qualified, held names exempt), not a recount over the not-held names only. A name with fewer than 200 closes passes (MAD set to +inf).
  - S2: sigma over the 126 French daily UMD sessions ending at the last session of month m-1, sqrt(252 * mean(u^2)). Downside robustness: mean over the same 126 of u^2 for u<0 only, times 2.
  - S3: I_B from compounded monthly Mkt-RF+RF over k-23..k; sigma^2_mkt = sample variance (ddof 1) of daily Mkt-RF over the 126 sessions to the end of month k; sigma^2_UMD = 21 * mean(u^2) over the same window; regression on k = Jan 1927 .. Nov 2007 (UMD_{k+1} up to Dec 2007), kappa = 1/median(raw_k) over k in 1927-2007 with all inputs.
  - Overlays: at each fill the split is reset to w; cost = cost_bps x |w_m - w_{m-1}| on the first session after the fill, plus the book's own (full-size) costs scaled by w; the first fill pays cost_bps/2 on the SPY sleeve's (1-w_0), as the engine charges half a round trip to establish a book. Turnover: w x book turnover + |dw| (one way).
  - S5: sub-book j is the base run at offset 5j, each worth a quarter at the common start, never rebalanced. Its own four-offset dispersion is zero by construction (it holds all four schedules), so the 'dispersion falls by a third' test is met mechanically and the verdict rests on the CAGR test; dispersion = sample standard deviation (ddof 1) of the four base CAGRs. Hoffstein's RTL (tracking error of each single schedule against the tranched book) is reported beside it. S5 not passing is 'reject' if its CAGR shortfall exceeds 0.5 pt in both halves, else 'inconclusive'.
  - Statistics: CAGR = compound daily growth to the power 252/sessions; Sharpe = mean(r - RF)/sd(r - RF) * sqrt(252) with French daily RF (sessions after French's last day use its last RF); TE and IR against SPY_TR (data/benchmarks.csv); turnover a year = one-way turnover % of the fills in the sample / years. Variant-minus-base gaps are means over the four offsets; the bootstrap applies one set of block indices to every series and RF.
  - Verdict (3.3) on each sample: pass = primary gap > 0 in both halves of that sample, ahead in >= 90% of draws, gap > 0 at all four offsets and > 0 at 20 bps, mean max-drawdown gap >= -2 pts, mean turnover gap <= +15 pts a year. Reject = behind in both halves or ahead in <= 20% of draws. Else inconclusive.

### Data basis (section 2 checks, run 10 Nov 2026 before the backtests)

- **Reported basis: the price store alone** (`data/prices` at commit 29d3022). This store holds the
  owner's import of the Johnbrick123 former-member rows (a4ef295) and 19 former members extended
  past the 10 Oct 2023 snapshot to their last month as members. No `--extra-prices` was used; 825
  symbols were loaded. Run outputs are in the session scratchpad: `prereg_runs/store_v3`.
- **Volume is split-adjusted** (store). Median volume over the 20 sessions after the split, divided by
  the 20 before, was:
  - 0.57 for AAPL on 9 Jun 2014 (7:1);
  - 1.01 for AAPL on 31 Aug 2020 (4:1);
  - 0.69 for NVDA on 10 Jun 2024 (10:1).

  An unadjusted series would jump by the split ratio. AAPL's pre-2014 volume (about 300M a day) is in
  post-split shares.
- **Sample dates.** Prices start on 2 Jan 2008, so the first monthly return is February 2008
  (confirmed). S1 can first be computed at the end of February 2011 (m0 = 2011-02). m0's signal fills
  on 1 Mar 2011 at offset 0, and in February at offsets 5, 10 and 15.
  - **Primary sample:** the sessions after 1 Mar 2011 up to 30 Oct 2026 (3,941 sessions). 30 Oct 2026
    is the last session of October, the last complete month on the day of the run, and is fixed.
  - **Secondary sample:** 2 Jan 2020 to 30 Oct 2026 (1,717 sessions).
- **Membership:** `index_history('sp500')`, **baseline 31 Dec 2009**, with 165 changes after it, so
  every signal in the sample is point in time. There are 856 ever-members, 353 of them former members.
- **Coverage.** There are 94,912 point-in-time member-months at the offset-0 signals, Feb 2011 to Oct
  2026. Of these, **94,385 (99.4%) have a price**, counted as a close in the month's last 6 sessions.
  - By year: 98.5-99.0% in 2011-2016, then 99.4-99.98% from 2017. From 2020 on it is 99.9% by this
    count (the data session's own count gives 100.0%).
  - The 527 member-months without a price are mostly reused or later tickers: FOXA (97 member-months;
    this was the 2013-2019 Twenty-First Century Fox), DOW (80; Dow Chemical before 2017), IR, HWM,
    SNDK, FOX and DELL, plus renamed symbols (CEG, PEAK, CDAY).
  - The 31 ever-member symbols with no price at all are almost all old tickers of renamed companies
    (FB, ANTM, UTX and others) that the timeline maps to today's symbol.
- **Sectors:** the record's map (`record_sector_map`), which uses today's labels, so a past sector is
  today's sector. 135 symbols have no sector (mostly the imported former members). They are capped
  together as "Other" under the 40% sector cap.
- **French data.** Four files: `F-F_Research_Data_Factors`, its daily file, `F-F_Momentum_Factor` and
  its daily file.
  - All four are **CRSP vintage 202609** (files dated 26 Oct 2026), with data through 30 Sep 2026.
  - Downloaded on 10 Nov 2026 from Kenneth French's site and frozen in the session's scratchpad
    (`french/`).
  - The m-1 lag rule is applied in S1, S2, S3 and C1. `data/french_umd.csv` was not used.
- **S4 proxy check.** Shares are proxied as market cap divided by the adjusted close of 9 Nov 2026.
  - If one member's shares had been 30% higher in 2011, its cell would change in 7.7% of 2011
    member-months (318 of 4,109).
  - On average 342 of about 500 members a month could be sorted in 2011. Former members have no market
    cap, so they are left out of the sort and pass the gate.
  - **Not checked:** dated share counts for two buyback and two issuance names. The store has no share
    history, so the proxy is unverified.

### Results

How to read the tables:

- Every figure is the mean over the four offsets (0, 5, 10 and 15 sessions before month end) of the
  variant minus the base, on the same sessions.
- Costs are 10 bps unless marked.
- The bootstrap uses 2,000 paired 63-session block draws, seed 20261110.
- CAGR gaps are in points; Sharpe gaps are in Sharpe units.

#### Primary sample, store (99.4% coverage) (2011-03-02 to 2026-10-30, halves split 2018-12-28)

Base (mean of 4 offsets, 10 bps): CAGR 13.53%, max DD -33.8%, Sharpe 0.70, vol 18.2%, turnover 499%/yr, TE 12.8%, IR -0.01; by offset 0/5/10/15 CAGR 14.0% / 14.1% / 12.5% / 13.5%, max DD -27.8% / -33.6% / -40.9% / -32.9%, Sharpe 0.73 / 0.73 / 0.65 / 0.70.

| | Metric | CAGR | Max DD | Sharpe | Turn./yr | Primary gap (90% range) | Ahead in | H1 / H2 | By offset 0/5/10/15 | Gap at 20 bps | ΔMDD | ΔTurn. | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | CAGR | 14.21% | -35.0% | 0.72 | 444 | +0.69 (-0.58 to +2.07) | 80.3% | +0.11 / +1.28 | +0.94 / -0.82 / +1.76 / +0.86 | +0.75 | -1.20 | -56 | **inconclusive** |
| S2 | Sharpe | 14.23% | -33.2% | 0.77 | 454 | +0.069 (+0.002 to +0.146) | 95.3% | +0.010 / +0.105 | +0.057 / +0.046 / +0.095 / +0.076 | +0.069 | +0.57 | -46 | **pass** |
| S3 | Sharpe | 14.61% | -33.5% | 0.81 | 276 | +0.105 (-0.070 to +0.292) | 83.4% | +0.036 / +0.147 | +0.082 / +0.077 / +0.153 / +0.107 | +0.116 | +0.30 | -223 | **inconclusive** |
| S4 | CAGR | 13.49% | -33.8% | 0.70 | 497 | -0.04 (-0.21 to +0.13) | 34.1% | -0.01 / -0.06 | +0.07 / -0.12 / +0.06 / -0.15 | -0.03 | +0.02 | -2 | **reject** |
| S5 | CAGR dispersion | 13.55% | -33.7% | 0.71 | 499 | base sd 0.72 pt vs 0 (by construction); CAGR vs mean base +0.02 | — | +0.02 / +0.01 | RTL 3.76 pt | +0.02 | +0.11 | -0 | pass |
| S6 | CAGR | 12.12% | -33.6% | 0.63 | 532 | -1.41 (-3.40 to -0.02) | 4.9% | -2.00 / -0.79 | -0.81 / -2.81 / -0.22 / -1.81 | -1.44 | +0.17 | +32 | **reject** |
| S7 | CAGR | 13.54% | -33.1% | 0.70 | 498 | +0.01 (-0.11 to +0.09) | 42.7% | -0.04 / +0.06 | +0.15 / -0.18 / -0.13 / +0.20 | +0.01 | +0.66 | -1 | **inconclusive** |
| C1 | Sharpe | 14.79% | -34.6% | 0.78 | 405 | +0.080 (-0.012 to +0.178) | 92.5% | +0.009 / +0.128 | +0.081 / -0.005 / +0.145 / +0.098 | +0.084 | -0.79 | -95 | **inconclusive** |
| C2 | CAGR | 12.83% | -34.2% | 0.64 | 425 | -0.70 (-2.46 to +1.02) | 22.9% | -1.09 / -0.29 | -0.59 / -1.91 / -0.18 / -0.12 | -0.61 | -0.37 | -74 | **reject** |

C1 against S1 alone: Sharpe gap +0.065 (+0.000 to +0.145), ahead in 95.1%, halves +0.007 / +0.099. S2 downside-variance robustness: Sharpe gap +0.069, ahead in 94.2%.

#### Secondary sample, store (99.4% coverage) (2020-01-02 to 2026-10-30, halves split 2023-05-31)

Base (mean of 4 offsets, 10 bps): CAGR 15.23%, max DD -33.1%, Sharpe 0.63, vol 21.9%, turnover 516%/yr, TE 16.6%, IR 0.04; by offset 0/5/10/15 CAGR 17.5% / 16.7% / 11.2% / 15.6%, max DD -26.5% / -33.1% / -40.9% / -31.9%, Sharpe 0.73 / 0.69 / 0.46 / 0.64.

| | Metric | CAGR | Max DD | Sharpe | Turn./yr | Primary gap (90% range) | Ahead in | H1 / H2 | By offset 0/5/10/15 | Gap at 20 bps | ΔMDD | ΔTurn. | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | CAGR | 16.78% | -34.7% | 0.67 | 464 | +1.55 (-1.00 to +3.75) | 81.2% | -0.75 / +4.31 | +2.16 / -1.61 / +4.19 / +1.47 | +1.60 | -1.58 | -52 | **inconclusive** |
| S2 | Sharpe | 16.44% | -33.1% | 0.72 | 419 | +0.095 (-0.017 to +0.260) | 92.3% | +0.124 / +0.085 | +0.077 / +0.058 / +0.144 / +0.102 | +0.098 | -0.04 | -97 | **pass** |
| S3 | Sharpe | 15.98% | -33.5% | 0.72 | 151 | +0.095 (-0.193 to +0.460) | 74.4% | +0.157 / +0.149 | +0.022 / +0.041 / +0.223 / +0.092 | +0.110 | -0.40 | -366 | **inconclusive** |
| S4 | CAGR | 15.23% | -33.1% | 0.63 | 514 | -0.01 (-0.28 to +0.18) | 39.6% | +0.01 / -0.01 | -0.03 / -0.28 / -0.05 / +0.34 | -0.00 | +0.01 | -2 | **inconclusive** |
| S5 | CAGR dispersion | 15.23% | -33.3% | 0.64 | 516 | base sd 2.82 pt vs 0 (by construction); CAGR vs mean base -0.00 | — | -0.04 / -0.03 | RTL 4.77 pt | -0.00 | -0.21 | -0 | pass |
| S6 | CAGR | 14.35% | -33.6% | 0.58 | 543 | -0.89 (-5.14 to +1.26) | 17.0% | -1.97 / +0.41 | +1.11 / -4.32 / +1.11 / -1.45 | -0.91 | -0.53 | +27 | **reject** |
| S7 | CAGR | 15.31% | -32.4% | 0.63 | 515 | +0.08 (-0.17 to +0.19) | 55.4% | -0.08 / +0.28 | +0.35 / -0.41 / -0.23 / +0.61 | +0.08 | +0.67 | -2 | **inconclusive** |
| C1 | Sharpe | 17.75% | -34.5% | 0.75 | 379 | +0.128 (-0.017 to +0.291) | 92.5% | +0.104 / +0.171 | +0.135 / -0.018 / +0.260 / +0.134 | +0.133 | -1.39 | -137 | **inconclusive** |
| C2 | CAGR | 14.99% | -33.9% | 0.59 | 451 | -0.25 (-3.74 to +2.65) | 33.2% | -2.98 / +3.02 | +0.36 / -4.32 / +1.90 / +1.06 | -0.17 | -0.84 | -65 | **inconclusive** |

C1 against S1 alone: Sharpe gap +0.089 (-0.011 to +0.252), ahead in 92.6%, halves +0.133 / +0.064. S2 downside-variance robustness: Sharpe gap +0.097, ahead in 91.0%.

### Verdicts (reported basis: store, 99.4% coverage)

| | Primary 2011-2026 | Secondary 2020-2026 |
|---|---|---|
| S1 residual blend | inconclusive | inconclusive |
| S2 UMD-volatility scaling | **pass** | **pass** |
| S3 Daniel-Moskowitz dynamic weight | inconclusive | inconclusive |
| S4 short-term-momentum gate | **reject** (both halves behind) | inconclusive |
| S5 four tranches | pass (mechanical: see below) | pass (mechanical) |
| S6 12-7 horizon | **reject** | **reject** |
| S7 MAD gate | inconclusive | inconclusive |
| C1 = S1 + S2 | inconclusive (offset 5 at -0.005) | inconclusive (offset 5 at -0.018) |
| C2 = S1 + sector gate | **reject** | inconclusive |

What the verdicts mean:

- **S2 passes every rule in both samples, but narrowly, and part of the gain is mechanical.**
  - In the primary sample its Sharpe is +0.069 higher (90% range +0.002 to +0.146). It is ahead in
    95.3% of draws, at all four offsets and at 20 bps.
  - The first half is barely ahead (+0.010). Max drawdown is not lower (+0.6 pt, within the 2-pt
    rule).
  - In 2020+ it is +0.095, ahead in 92.3% of draws.
  - The diagnostic below shows that about half of the Sharpe gain is SPY blending.
  - Under 3.3, S2 is a candidate for a forward shadow. That is the owner's decision.
- **C1** is ahead on Sharpe (+0.080, 92.5% of draws) but behind at offset 5 (-0.005), so it does not
  pass. Against S1 alone it is ahead (+0.065, 95.1%). Its gain is S2's overlay, not S1.
- **S1** is ahead on CAGR: +0.69 pt in the primary sample and +1.55 pt in 2020+. Turnover is 56 pts a
  year lower, but max drawdown is 1.2 pts worse. It is ahead in only 80% of draws and behind at
  offset 5, so it is inconclusive.
- **S3** raises Sharpe (+0.105), mostly by holding SPY.
  - Its weight averaged 0.44: below 1 at 90% of fills, and as low as 0. The spec expected w = 1 in
    most months.
  - The reason: UMD's volatility in 2011-2026 is above its 1927-2007 median, and κ sets that median to
    1.
  - It is ahead in 83.4% of draws, so it is inconclusive.
- **S5 meets both written tests, but the first is met by construction.** The tranched book holds all
  four schedules, so its four-offset dispersion is zero.
  - Its CAGR is within 0.5 pt of the base's mean (+0.02 pt; -0.00 in 2020+).
  - What it removes is timing luck. The four base schedules span 1.56 pts of CAGR in the primary sample
    (sd 0.72 pt) and 6.34 pts in 2020+ (sd 2.82 pt). Offset 10 had a -40.9% drawdown, against -27.8%
    at offset 0.
  - Hoffstein's RTL (a single schedule's tracking error against the tranches) is 3.8 pts a year (4.8
    in 2020+).
  - The verdict says tranching costs nothing in return. It does not say it adds any.
- **S6 is rejected in both samples:** -1.41 pt a year, both halves behind, ahead in 4.9% of draws,
  turnover 32 pts higher.
- **C2 is rejected on the primary sample** (-0.70 pt, both halves behind, 22.9% of draws) and is
  inconclusive in 2020+. The sector gate that passed on today's S&P 1500 list does not add to S1 on
  point-in-time S&P 500 data.
- **S4 is rejected on the primary sample** (-0.04 pt, behind in both halves, -0.01 and -0.06). It is
  inconclusive in 2020+ (-0.01 pt).
- **S7** is within 0.1 pt of the base, with no consistent sign.

### Diagnostic: how much of S2 is SPY blending (post hoc, not a verdict)

This was added after the results were seen. It is not a pre-registered test, and it does not change
S2's verdict.

The comparison book is constant-weight. At every fill it holds the base book at S2's average weight
for that sample (the mean over all four offsets' fills in the sample) and the rest in SPY. It pays the
same costs as S2: 10 bps on the sleeve, with the book's own trades scaled by the weight. All figures
are means over the four offsets.

| Sample | S2 mean weight | Base CAGR / Sharpe | Constant mix CAGR / Sharpe | S2 CAGR / Sharpe | Mix minus base | S2 minus mix |
|---|---|---|---|---|---|---|
| Primary 2011-2026 | 0.841 | 13.53% / 0.702 | 13.68% / 0.733 | 14.23% / 0.770 | +0.15 pt / +0.032 | +0.55 pt / +0.037 |
| Secondary 2020-2026 | 0.700 | 15.23% / 0.627 | 15.40% / 0.675 | 16.44% / 0.722 | +0.16 pt / +0.048 | +1.04 pt / +0.047 |

Read: the constant mix accounts for about half of S2's Sharpe gain (+0.032 of +0.069 in the primary
sample, +0.048 of +0.095 in 2020+). It accounts for little of the CAGR gain: +0.15 of +0.70 pt, and
+0.16 of +1.21 pt. The timing of S2's weight is worth about +0.04 Sharpe and +0.5 to +1.0 pt a year
on these samples. No bootstrap was run on this difference.

### Comparison with the previous basis (store_v2) (reported, not a verdict)

store_v2 is the store after the import, but before the 19 former members were extended past
10 Oct 2023 (99.0% coverage). Each cell shows the verdict, with the primary gap and bootstrap share at
10 bps in brackets (S5: CAGR against the base's mean).

| Variant | Primary store_v3 | Primary store_v2 | 2020+ store_v3 | 2020+ store_v2 |
|---|---|---|---|---|
| S1 | inconclusive (+0.69 pt CAGR, 80.3%) | inconclusive (+0.61 pt CAGR, 77.7%) | inconclusive (+1.55 pt CAGR, 81.2%) | inconclusive (+1.38 pt CAGR, 77.2%) |
| S2 | pass (+0.069 Sharpe, 95.3%) | pass (+0.068 Sharpe, 95.4%) | pass (+0.095 Sharpe, 92.3%) | pass (+0.095 Sharpe, 92.2%) |
| S3 | inconclusive (+0.105 Sharpe, 83.4%) | inconclusive (+0.106 Sharpe, 83.5%) | inconclusive (+0.095 Sharpe, 74.4%) | inconclusive (+0.096 Sharpe, 74.5%) |
| S4 | reject (-0.04 pt CAGR, 34.1%) | inconclusive (-0.00 pt CAGR, 46.9%) | inconclusive (-0.01 pt CAGR, 39.6%) | inconclusive (+0.07 pt CAGR, 64.0%) |
| S5 | pass (+0.02 pt CAGR) | pass (+0.02 pt CAGR) | pass (-0.00 pt CAGR) | pass (-0.01 pt CAGR) |
| S6 | reject (-1.41 pt CAGR, 4.9%) | reject (-1.40 pt CAGR, 4.8%) | reject (-0.89 pt CAGR, 17.0%) | reject (-0.86 pt CAGR, 17.1%) |
| S7 | inconclusive (+0.01 pt CAGR, 42.7%) | inconclusive (+0.01 pt CAGR, 42.7%) | inconclusive (+0.08 pt CAGR, 55.4%) | inconclusive (+0.08 pt CAGR, 55.4%) |
| C1 | inconclusive (+0.080 Sharpe, 92.5%) | inconclusive (+0.077 Sharpe, 92.0%) | inconclusive (+0.128 Sharpe, 92.5%) | inconclusive (+0.122 Sharpe, 91.4%) |
| C2 | reject (-0.70 pt CAGR, 22.9%) | reject (-0.68 pt CAGR, 23.7%) | inconclusive (-0.25 pt CAGR, 33.2%) | inconclusive (-0.21 pt CAGR, 33.4%) |

Base primary: store_v3 13.53% / -33.8% / 0.70; store_v2 13.52% / -33.8% / 0.70

Base secondary: store_v3 15.23% / -33.1% / 0.63; store_v2 15.21% / -33.1% / 0.62

The only verdict that changed is S4 on the primary sample. Its gap went from -0.00 pt to -0.04 pt,
and its halves from -0.01 / +0.00 to -0.01 / -0.06. With both halves now behind, S4 moves from
inconclusive to reject. Every other gap moved by less than 0.2 pt of
CAGR or 0.01 Sharpe.

Two earlier states of the data, both run before the import with the same code and specifications:

- **The store with 91.4% coverage.** The base CAGR is 0.5 pt a year higher (14.07%), which is the
  survivorship the import removed. S4 was a reject on the primary sample, and C1 was inconclusive.
- **The store plus the research-only file (98.6%).** C1 passed on the primary sample, with offset 5 at
  +0.017. Everything else matched store_v2.

### Bug fixes and deviations

- **Spec fixes:** none were needed after a run. No specification was changed and no neighbour was
  added.
- **Harness changes made while the first runs were going.** Neither touches a reported number:
  - S1's residual regression no longer requires three stocks in the cross-section. A two-stock
    synthetic test failed; real runs have hundreds.
  - The overlay's cost is taken from the account pro rata. Overlays are computed only in `report`,
    which ran after the change.
- **S5's dispersion test is degenerate as written** (see above). It is reported, not changed.
- **Readings already listed under "Fixed before the first run":**
  - S1's z(base) is taken over the day's members; the composite is taken over every priced column.
  - S4 and S6 use offset-shifted month ends; S1 uses calendar month ends.
  - S7 uses the engine's drop over all the qualified names.
- **Found in passing, not part of this study:** `scripts/research_filters.py` trims prices to the end
  of the last complete month, and `completed_month_window` then treats that month as still in
  progress. Its runs therefore end a month earlier than its report's label says. Not fixed here.

### What was not checked

- **S4's share counts:** there is no share history, so turnover uses today's shares.
- **Imported former-member prices:** not checked against a second source in this study (the data
  session checked them; see docs/DATA_CORRECTNESS.md). They carry no GICS sector.
- **Remaining survivorship:** 0.6% of member-months have no price, mostly before 2017.
- **French revisions:** the 202609 files are frozen; a later vintage may differ.
- **Live use:** French published September 2026 on 26 Oct 2026, so in real time an end-of-October
  signal could not always have used month m-1. A live S2 needs the spec's "latest published month"
  fallback. The backtest assumes m-1 was available.
- **Walk-forward:** none was part of this pre-registration, and none was run.

---

## Stage 2: combinations (pre-registered 10 Nov 2026)

Owner, 10 Nov 2026: "Continue testing other combinations also and let me know final results."
This section was written before any stage-2 run. The component specifications are stage 1's,
unchanged (`scripts/research_prereg.py`).

- **Components.** Only those not rejected in stage 1 are used.
  - **Selection:** S1 (score blend), S4 (gate) and S7 (drop), each on or off. That gives 8 selection
    sets, including the base. S6 and C2 were rejected and are excluded.
  - **Exposure overlay:** none, S2 or S3. They are mutually exclusive.
  - **Tranching (S5):** off, or on as the four-offset tranched book.
  - **Total:** 8 × 3 × 2 = 48 combinations. The base is one of them.
- **Feasibility.** If S1, S4 and S7 cannot be active together in one engine run, the infeasible sets
  are named and dropped, and nothing is substituted for them.
- **Statistics.** Every combination's non-tranched statistic is the mean over the four offsets, as in
  stage 1, at 10 bps. 20 bps is reported as a sensitivity.
- **Selection rule.** It is applied on the in-sample period only, 3 Mar 2011 to 31 Dec 2019. The
  chosen combination is the one with the highest CAGR among those whose max drawdown is no more than
  2 pts worse than the base's in that period. Ties go to the combination with fewer components.
- **Out-of-sample test.** The chosen combination is judged once, on 2 Jan 2020 to 30 Oct 2026,
  against the base. It must pass all of these:
  1. CAGR gap > 0, and Sharpe gap > 0.
  2. Ahead in at least 90% of paired block bootstrap draws (63-session blocks, 2,000 draws, seed
     20261110).
  3. Ahead at all four offsets.
  4. Ahead at 20 bps.
  5. Max drawdown no more than 2 pts worse.
  6. Deflated Sharpe ratio (Bailey & López de Prado 2014) of the chosen combination's in-sample Sharpe
     of at least 0.95. The test uses N = the number of combinations actually evaluated, the variance of
     the in-sample Sharpe ratios across them, and the skew and kurtosis of the chosen series.
- **Verdict.** Pass; reject (behind out of sample on CAGR); or inconclusive.
- **Reporting.** All 48 combinations (or the feasible number) go in a table, with in-sample and
  out-of-sample CAGR, max drawdown and Sharpe. The out-of-sample rank of the chosen combination among
  all of them is also reported.
- **No additions.** No combination or rule may be added after a result is seen.

### Implementation readings (fixed before the first stage-2 run)

- **Feasibility.** S1, S4 and S7 can be active together. S1 is `_research_score`. S4 is
  `_research_gate` and S7 is `_research_values` with `research_drop` 0.2. Both act through
  `research_gate_on` "buy", which they share, and the engine applies gate and drop together. All 8
  selection sets are therefore feasible and no set is dropped.
- **Stage-1 runs reused.** The runs for the base, S1, S4 and S7 (store_v3, offsets 0/5/10/15, 10 and
  20 bps) are reused, since the data are unchanged since store_v3. The 4 new selection sets add 32
  engine runs. Whether reuse is safe is checked by rerunning one base run and comparing it bit for
  bit.
- **Overlays.** An overlay is applied to a selection set's daily returns exactly as stage 1 applies
  S2 and S3 (C1 is S1 with S2).
- **Tranched combinations.** Sub-book j is the combination at offset 5j, each worth a quarter at the
  common start (1 Mar 2011 close), never rebalanced. Its statistic is the one series, not a mean over
  offsets.
- **In-sample period.** The sessions after the 1 Mar 2011 fill up to 31 Dec 2019. The first return is
  2 Mar 2011, as in stage 1's primary sample; "3 Mar" is read as the stage-1 start, one session
  apart.
  - **Out-of-sample period:** 2 Jan 2020 to 30 Oct 2026.
- **Base drawdown limit.** The limit is set by the base's in-sample max drawdown, the mean over the
  four offsets. A combination's max drawdown is its own mean over the offsets, or its single series
  when tranched.
- **Components counted for ties:** S1, S4, S7, an overlay and tranching count one each.
- **Out-of-sample checks:**
  - Gaps are the combination minus the base (mean over offsets), on the same sessions.
  - Check 2 uses the CAGR gap, the selection metric; the Sharpe-gap share is reported beside it.
  - Check 3 compares the combination at offset o with the base at offset o. A tranched combination is
    compared with the base at each offset.
  - Check 4 is the CAGR gap at 20 bps.
  - Check 5 is the mean max-drawdown gap.
  - The bootstrap applies one set of block indices to every series, as in stage 1.
- **Deflated Sharpe ratio (Bailey & López de Prado 2014).** All Sharpe ratios are daily: annualised
  Sharpe / √252, on returns in excess of French's daily risk-free rate.
  - Expected maximum: SR* = √V × ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))). Here γ = 0.5772
    (Euler-Mascheroni), N = 48 (all evaluated, the base included), and V = the variance across the 48
    in-sample Sharpe ratios.
  - DSR = Φ((SR − SR*) √(T − 1) / √(1 − g₃ SR + (g₄ − 1)/4 SR²)). SR = the chosen combination's
    in-sample Sharpe; T = in-sample sessions.
  - g₃ and g₄ are the skewness and the (non-excess) kurtosis of the chosen series' daily excess
    returns. For a non-tranched combination they are the means over the four offsets.
- **If the base itself is chosen,** no combination is selected and the verdict is "none chosen".


### Stage 2 results (10 Nov 2026)

`scripts/research_prereg_stage2.py`; store at commit c8a02ec (data identical to store_v3: a fresh
base run matched the stored stage-1 run bit for bit, so the 96 stage-1 run files were reused and 32
new engine runs added). All 8 selection sets were feasible; nothing was dropped. N = 48. Outputs:
session scratchpad `prereg_runs/stage2`.

Chosen in sample: **S1+S3+S5** (3 components). In-sample sessions 2224 (to 2019-12-31); out-of-sample 1717 (2 Jan 2020 to 2026-10-30). Base in-sample max drawdown -20.87%, so the limit was -22.87%; 48 of 48 combinations eligible.

| | In sample: CAGR / MDD / Sharpe | Out of sample: CAGR / MDD / Sharpe | OOS at 20 bps CAGR |
|---|---|---|---|
| Base | 12.25% / -20.9% / 0.817 | 15.23% / -33.1% / 0.627 | 14.64% |
| Chosen: S1+S3+S5 | 13.69% / -19.6% / 0.920 | 16.39% / -34.0% / 0.733 | 16.23% |

Out of sample, chosen minus base: CAGR +1.16 pt (90% range -7.46 to +8.51; ahead in 60.0% of draws), Sharpe +0.106 (ahead in 75.8%), max drawdown -0.92 pt; by offset 0/5/10/15 CAGR -1.12 / -0.26 / +5.22 / +0.79; at 20 bps +1.59 pt.

Deflated Sharpe ratio: in-sample Sharpe 0.920 a year (0.0579 a day), N = 48, variance of the 48 in-sample daily Sharpe ratios 6.996e-06, expected maximum SR* = 0.0060 a day (0.095 a year), T = 2224, skew -0.484, kurtosis 7.03: **DSR = 0.992**.

Checks: 1 yes; 2 NO; 3 NO; 4 yes; 5 yes; 6 yes. **Verdict: inconclusive.** Out-of-sample CAGR rank of the chosen combination: 31 of 48.

| # | Combination | Components | IS CAGR | IS MDD | IS Sharpe | Eligible | OOS CAGR | OOS MDD | OOS Sharpe | OOS rank | OOS CAGR at 20 bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | base | 0 | 12.25% | -20.9% | 0.817 | yes | 15.23% | -33.1% | 0.627 | 45 | 14.64% |
| 2 | S5 | 1 | 12.27% | -18.9% | 0.830 | yes | 15.23% | -33.3% | 0.636 | 46 | 14.64% |
| 3 | S2 | 1 | 12.56% | -20.9% | 0.838 | yes | 16.44% | -33.1% | 0.722 | 21 | 15.95% |
| 4 | S2+S5 | 2 | 12.58% | -18.9% | 0.851 | yes | 16.41% | -33.4% | 0.729 | 29 | 15.92% |
| 5 | S3 | 1 | 13.57% | -20.2% | 0.907 | yes | 15.98% | -33.5% | 0.722 | 37 | 15.80% |
| 6 | S3+S5 | 2 | 13.57% | -18.7% | 0.914 | yes | 15.97% | -33.5% | 0.722 | 39 | 15.80% |
| 7 | S1 | 1 | 12.28% | -21.2% | 0.813 | yes | 16.78% | -34.7% | 0.666 | 16 | 16.24% |
| 8 | S1+S5 | 2 | 12.30% | -20.6% | 0.825 | yes | 16.80% | -35.0% | 0.676 | 14 | 16.26% |
| 9 | S1+S2 | 2 | 12.56% | -21.2% | 0.833 | yes | 17.75% | -34.5% | 0.755 | 8 | 17.31% |
| 10 | S1+S2+S5 | 3 | 12.58% | -20.6% | 0.845 | yes | 17.77% | -34.8% | 0.763 | 7 | 17.33% |
| 11 | S1+S3 | 2 | 13.69% | -20.3% | 0.914 | yes | 16.39% | -34.0% | 0.732 | 32 | 16.23% |
| 12 | **S1+S3+S5** | 3 | 13.69% | -19.6% | 0.920 | yes | 16.39% | -34.0% | 0.733 | 31 | 16.23% |
| 13 | S4 | 1 | 12.19% | -20.9% | 0.813 | yes | 15.23% | -33.1% | 0.627 | 47 | 14.64% |
| 14 | S4+S5 | 2 | 12.22% | -18.9% | 0.827 | yes | 15.21% | -33.3% | 0.635 | 48 | 14.62% |
| 15 | S4+S2 | 2 | 12.53% | -20.9% | 0.837 | yes | 16.43% | -33.1% | 0.722 | 22 | 15.95% |
| 16 | S4+S2+S5 | 3 | 12.56% | -18.9% | 0.850 | yes | 16.40% | -33.4% | 0.728 | 30 | 15.91% |
| 17 | S4+S3 | 2 | 13.58% | -20.2% | 0.908 | yes | 15.97% | -33.5% | 0.721 | 38 | 15.80% |
| 18 | S4+S3+S5 | 3 | 13.59% | -18.7% | 0.915 | yes | 15.97% | -33.5% | 0.722 | 40 | 15.79% |
| 19 | S7 | 1 | 12.21% | -20.9% | 0.813 | yes | 15.31% | -32.4% | 0.633 | 44 | 14.72% |
| 20 | S7+S5 | 2 | 12.23% | -18.9% | 0.827 | yes | 15.32% | -32.7% | 0.643 | 43 | 14.73% |
| 21 | S7+S2 | 2 | 12.53% | -20.9% | 0.836 | yes | 16.49% | -32.6% | 0.728 | 18 | 16.01% |
| 22 | S7+S2+S5 | 3 | 12.55% | -18.9% | 0.849 | yes | 16.47% | -32.8% | 0.735 | 20 | 15.98% |
| 23 | S7+S3 | 2 | 13.56% | -20.2% | 0.906 | yes | 16.00% | -33.3% | 0.724 | 34 | 15.83% |
| 24 | S7+S3+S5 | 3 | 13.56% | -18.7% | 0.913 | yes | 15.99% | -33.3% | 0.725 | 36 | 15.82% |
| 25 | S1+S4 | 2 | 12.13% | -21.1% | 0.805 | yes | 16.81% | -34.7% | 0.667 | 13 | 16.27% |
| 26 | S1+S4+S5 | 3 | 12.16% | -20.7% | 0.817 | yes | 16.85% | -35.1% | 0.678 | 11 | 16.31% |
| 27 | S1+S4+S2 | 3 | 12.45% | -21.1% | 0.827 | yes | 17.80% | -34.5% | 0.757 | 5 | 17.36% |
| 28 | S1+S4+S2+S5 | 4 | 12.47% | -20.7% | 0.839 | yes | 17.84% | -34.8% | 0.767 | 2 | 17.40% |
| 29 | S1+S4+S3 | 3 | 13.66% | -20.2% | 0.912 | yes | 16.41% | -34.0% | 0.733 | 27 | 16.25% |
| 30 | S1+S4+S3+S5 | 4 | 13.66% | -19.5% | 0.918 | yes | 16.42% | -34.0% | 0.735 | 25 | 16.26% |
| 31 | S1+S7 | 2 | 12.24% | -21.2% | 0.811 | yes | 16.81% | -34.1% | 0.670 | 12 | 16.27% |
| 32 | S1+S7+S5 | 3 | 12.26% | -20.6% | 0.823 | yes | 16.85% | -34.5% | 0.681 | 9 | 16.31% |
| 33 | S1+S7+S2 | 3 | 12.52% | -21.2% | 0.831 | yes | 17.80% | -34.0% | 0.760 | 6 | 17.35% |
| 34 | S1+S7+S2+S5 | 4 | 12.54% | -20.6% | 0.843 | yes | 17.84% | -34.3% | 0.770 | 3 | 17.39% |
| 35 | S1+S7+S3 | 3 | 13.66% | -20.3% | 0.912 | yes | 16.41% | -33.8% | 0.735 | 28 | 16.25% |
| 36 | S1+S7+S3+S5 | 4 | 13.66% | -19.6% | 0.918 | yes | 16.41% | -33.9% | 0.736 | 26 | 16.25% |
| 37 | S4+S7 | 2 | 12.17% | -20.9% | 0.812 | yes | 15.36% | -32.4% | 0.635 | 41 | 14.77% |
| 38 | S4+S7+S5 | 3 | 12.21% | -18.9% | 0.826 | yes | 15.34% | -32.7% | 0.644 | 42 | 14.75% |
| 39 | S4+S7+S2 | 3 | 12.52% | -20.9% | 0.835 | yes | 16.52% | -32.6% | 0.729 | 17 | 16.03% |
| 40 | S4+S7+S2+S5 | 4 | 12.54% | -18.9% | 0.849 | yes | 16.48% | -32.8% | 0.735 | 19 | 15.99% |
| 41 | S4+S7+S3 | 3 | 13.58% | -20.2% | 0.908 | yes | 16.00% | -33.3% | 0.724 | 33 | 15.83% |
| 42 | S4+S7+S3+S5 | 4 | 13.59% | -18.7% | 0.915 | yes | 15.99% | -33.3% | 0.725 | 35 | 15.82% |
| 43 | S1+S4+S7 | 3 | 12.09% | -21.1% | 0.803 | yes | 16.79% | -34.2% | 0.669 | 15 | 16.26% |
| 44 | S1+S4+S7+S5 | 4 | 12.12% | -20.7% | 0.815 | yes | 16.85% | -34.5% | 0.681 | 10 | 16.31% |
| 45 | S1+S4+S7+S2 | 4 | 12.41% | -21.1% | 0.825 | yes | 17.82% | -34.1% | 0.762 | 4 | 17.38% |
| 46 | S1+S4+S7+S2+S5 | 5 | 12.43% | -20.7% | 0.837 | yes | 17.88% | -34.4% | 0.772 | 1 | 17.44% |
| 47 | S1+S4+S7+S3 | 4 | 13.63% | -20.2% | 0.910 | yes | 16.43% | -33.8% | 0.736 | 24 | 16.27% |
| 48 | S1+S4+S7+S3+S5 | 5 | 13.63% | -19.5% | 0.917 | yes | 16.43% | -33.9% | 0.737 | 23 | 16.27% |

Hindsight, not a verdict: the five highest out-of-sample CAGRs were S1+S4+S7+S2+S5 17.88% (in sample 12.43%, eligible); S1+S4+S2+S5 17.84% (in sample 12.47%, eligible); S1+S7+S2+S5 17.84% (in sample 12.54%, eligible); S1+S4+S7+S2 17.82% (in sample 12.41%, eligible); S1+S4+S2 17.80% (in sample 12.45%, eligible).

Reading it:

- **Chosen: S1 + S3 + S5** (residual blend, Daniel-Moskowitz weight with an SPY sleeve, four
  tranches), the highest in-sample CAGR (13.69% against the base's 12.25%), ahead of S1 + S3
  without tranches by 0.001 pt, so the tie rule did not apply. Every combination met the drawdown
  limit in sample.
- **Verdict: inconclusive.** Out of sample it is ahead on CAGR (+1.16 pt) and Sharpe (+0.106), at
  20 bps and within the drawdown limit (−0.9 pt), and its DSR is 0.992; but it is ahead in only 60.0%
  of bootstrap draws (90% range −7.5 to +8.5 pt) and behind the base at offsets 0 and 5 (−1.12 and
  −0.26 pt). Its gain comes almost entirely from offset 10 (+5.22 pt), the base's worst schedule.
- **Out-of-sample rank: 31 of 48.** What won in sample (S3's de-risking, which held SPY at a mean
  weight of 0.44 through a strong 2011-2019 market) was mid-table after 2020; every S2-with-S1
  combination did better out of sample. That reversal is the reason a single in-sample pick is judged
  once and not replaced.
- **The DSR passes but says little here.** The 48 combinations are close variants of one book (the
  in-sample daily Sharpe ratios have a variance of 7.0e-6), so the expected maximum Sharpe of 48
  trials is only 0.095 a year, and DSR tests the chosen Sharpe against that, not against the base.
- **Hindsight, not a verdict:** the five best out-of-sample CAGRs all combine S1 with S2 (with S4,
  S7 or S5 added, at 17.80-17.88% against the base's 15.23%). They ranked 24th-32nd of 48 by
  in-sample CAGR (12.41-12.54%) and would not have been chosen by the rule.
- **Not checked:** a walk-forward with re-selection each year; bootstrap of the selection step
  itself; a second out-of-sample period.


---

## Tranching for the live book: test before any change (10 Nov 2026)

Owner, 10 Nov 2026: "Split the live book into four weekly tranches ... Test it
first." From the stage-1 base runs (store_v3; the live configuration, whose
forward-dated rules are off before 30 Nov 2026), Mar 2011 to Oct 2026. The
live book signals on the month's last session: offset 0.

| 10 bps | CAGR | Max DD | Sharpe | Worst calendar year | Trade tickets a year |
|---|---|---|---|---|---|
| Offset 0 (live) | 14.0% | −27.8% | 0.82 | −7.0% | 196 |
| Offset 5 | 14.1% | −33.6% | 0.82 | −15.3% | 199 |
| Offset 10 | 12.5% | −40.9% | 0.73 | −15.3% | 198 |
| Offset 15 | 13.5% | −32.9% | 0.78 | −10.7% | 197 |
| Four tranches | 13.6% | −33.7% | 0.80 | −11.5% | 790 |

2020-2026: offset 0 17.5% (max DD −26.5%), tranches 15.2% (−33.3%), offset 10
11.2% (−40.9%). At 20 bps every figure is about 0.6 pt lower; the ranking is
unchanged. Turnover as a share of the book is the same (about 500% a year), so
costs are the same in percent; trade tickets are four times as many, each a
quarter the size ($12,500 positions on the $1M book).

The spread between the best and worst schedule in a single calendar year
averaged 9.4 pts (2020: offset 0 +16.7%, offset 10 −7.0%; 2026 to October: 27%
to 45%).

Reading: tranching does not raise the expected return; it replaces one draw
from the four schedules with their average. The live schedule (offset 0) was
the best of the four over 2011-2026 and 2020-2026, but it was not chosen by
backtest (it is the month-end convention carried from Paresh), so there is no
evidence that it will stay the best: before the fact, the expected result of
any one schedule is about the tranched one. Against offset 0's own history,
tranching would have cost 0.4 pt a year (2.3 pts in 2020-2026) and 6 pts of
drawdown; against the worst schedule it would have saved 1.1 pt and 7 pts.
Not tested: weekly rebalancing of the four tranches back to equal weight, and
the live rules after 30 Nov 2026 (hold cap, six-monthly reset) inside tranches.

---

## Stage 3: the framework itself (pre-registered 10 Nov 2026, before any run)

Owner, 10 Nov 2026: "may be our framework is wrong ... there must be issue with
my chosen universe". Moving down in size was tested and was worse (S&P 400 and
600, 2020-2026). The gap found instead: the book is equal-weight, measured
against a cap-weighted index; the cap-weighted S&P 500 beat the equal-weight
one by 1.7 pts a year over 2011-2026 (3.2 since 2020). Three tests of the
framework, each against the stage-1 base with everything else unchanged:

- **F1 Raw momentum.** `score_method="return"`: the same five calendar windows
  and weights (10/30/30/20/10), each window's plain return instead of its
  volatility-adjusted return. Question: does the volatility adjustment keep the
  book out of volatile leaders?
- **F2 Size-weighted book.** The same 20 names, weighted by each holding's
  63-session mean traded value (split-adjusted close x volume) to the signal
  date, a size proxy known at the time for every stock (today's market caps
  exist only for today's members, so weighting by them would drop former
  members: survivorship). A holding with no traded value (some Stonks/tickers
  files have no volume) gets the median weight of the others. Stock cap 15%
  (the owner's hold cap), sector cap 40%; weights reset at each monthly fill,
  as equal weight is. Question: does weighting like the index close the 1.7-pt
  gap?
- **F3 Fifty names.** `top_n=50`, `buffer_n=100` (the live 1:2 ratio), stock
  cap 5%, sector cap 40%. Question: is 20 names too concentrated?

Runs, statistics and verdicts as stage 1 (section 3): four offsets, 10 and 20
bps, halves, 2,000-draw block bootstrap, pass/reject/inconclusive by section
3.3 on the CAGR gap, on both the primary (Mar 2011 - Oct 2026) and the 2020+
samples. There is nothing to tune, so no sample is held out; with three tests
about 0.3 false passes are expected by luck. Reported beside each: CAGR
against the cap-weighted S&P 500 with dividends and against the equal-weight
point-in-time S&P 500, and the share of months ahead of each. No variant is
added after a result is seen.


### Stage 3 results (10 Nov 2026)

How it was run:

- **Script:** `scripts/research_prereg_stage3.py`, on the store at the current head with no extra
  file.
- **Base:** reused from store_v3 (`prereg_runs/store_v3`). A fresh `base_o0_c10` matched it bit for
  bit.
- **New runs:** 24 (F1, F2 and F3 at four offsets, at 10 and 20 bps). Outputs are in the session
  scratchpad under `prereg_runs/stage3`.
- **Statistics:** stage 1's section 3. Gaps are means over the four offsets at 10 bps. Verdicts are
  by section 3.3 on the CAGR gap.

Implementation readings, fixed before the run:

- **F2 traded value.**
  - The size proxy is split-adjusted close (the store's Close, before dividends) times volume. It is
    averaged over the sessions in the last 63 that have both, up to and including the signal date.
  - A holding with no traded value in that window gets the median of the other holdings.
  - Weights are projected onto the 15% stock cap and the 40% sector cap by the engine's `apply_caps`,
    which moves the excess into headroom. They are reset at each fill.
  - The sector slot rule is unchanged: 8 names a sector. At equal targets min(1/20, 15%) = 5%, the
    same as the base, so the 20 names are the base's.
  - The engine hook is `weight_method="Traded Value"` with `_research_size`. It is off by default,
    and the golden run is unchanged (tests/test_backtest_prereg_hooks.py).
- **F1** is `score_method="return"`. **F3** is `top_n=50` and `buffer_n=100`, with the 5% stock cap
  and 40% sector cap. At 2% targets the sector slot rule allows 20 names a sector.
- **Equal-weight point-in-time S&P 500.** For month k it is the mean, over the members at the end of
  month k-1, of their month-k total return. Returns come from `price_store.adjusted_close`
  month-end closes, with the 5-session stale-anchor rule.
  - A member with no close at either month end is left out. On average 499 of 502 members a month
    were priced (503 of 504 from 2020).
  - It is a monthly series, so its max drawdown and Sharpe are monthly; its Sharpe uses French
    monthly RF.
- **SPY_TR** comes from `data/benchmarks.csv`, on daily data, the same sessions as the book.
- **"Months ahead"** is the share of calendar months in which the book's compounded daily return
  beat the benchmark's month, averaged over the four offsets. The primary sample's months are Mar
  2011 to Oct 2026; March 2011 starts at the 1 Mar fill.

#### Primary sample (2011-03-02 to 2026-10-30, 3941 sessions, halves split 2018-12-28; benchmark months 2011-03 to 2026-10)

| Book | CAGR | Max DD | Sharpe | Turn./yr | CAGR vs SPY_TR | CAGR vs EW S&P 500 | Months ahead of SPY_TR | Months ahead of EW | CAGR gap vs base (90% range) | Ahead in | H1 / H2 | By offset 0/5/10/15 | Gap at 20 bps | ΔMDD | ΔTurn. | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 13.53% | -33.8% | 0.70 | 499 | -0.32 | +1.55 | 50% | 54% | — | — | — | 14.0% / 14.1% / 12.5% / 13.5% (CAGR) | — | — | — | — |
| F1: Raw momentum (score_method 'return') | 14.06% | -35.8% | 0.64 | 457 | +0.21 | +2.08 | 51% | 53% | +0.53 (-2.77 to +4.14) | 60.8% | +0.17 / +0.89 | +0.45 / -0.18 / +0.50 / +1.34 | +0.57 | -2.05 | -42 | **inconclusive** |
| F2: Traded-value weights (63 sessions), stock cap 15%, sector 40% | 17.32% | -31.5% | 0.83 | 547 | +3.47 | +5.34 | 55% | 57% | +3.79 (+1.81 to +6.54) | 100.0% | +1.29 / +6.46 | +4.50 / +3.99 / +3.44 / +3.24 | +3.72 | +2.26 | +48 | **inconclusive** |
| F3: Fifty names, buffer 100 | 11.27% | -33.2% | 0.63 | 408 | -2.58 | -0.70 | 49% | 53% | -2.25 (-4.53 to -0.39) | 2.4% | +0.08 / -4.65 | -2.32 / -2.80 / -1.78 / -2.11 | -2.14 | +0.59 | -92 | **reject** |

Benchmarks: SPY_TR 13.85% / -33.7% / 0.76 (CAGR / max DD / Sharpe, daily); equal-weight point-in-time S&P 500 11.98% / -27.6% / 0.71 (monthly; 499 of 502 members priced a month on average). Sharpe of SPY_TR on French daily RF, of the EW index on French monthly RF.

Verdict reasons: F1 inconclusive (bootstrap 60.8% < 90%, not ahead at every offset, max drawdown > 2 pts worse); F2 inconclusive (turnover > 15 pts higher); F3 reject (halves, bootstrap 2.4% < 90%, not ahead at every offset, not ahead at 20 bps).

#### Secondary sample (2020-01-02 to 2026-10-30, 1717 sessions, halves split 2023-05-31; benchmark months 2020-01 to 2026-10)

| Book | CAGR | Max DD | Sharpe | Turn./yr | CAGR vs SPY_TR | CAGR vs EW S&P 500 | Months ahead of SPY_TR | Months ahead of EW | CAGR gap vs base (90% range) | Ahead in | H1 / H2 | By offset 0/5/10/15 | Gap at 20 bps | ΔMDD | ΔTurn. | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 15.23% | -33.1% | 0.63 | 516 | +0.30 | +3.59 | 51% | 58% | — | — | — | 17.5% / 16.7% / 11.2% / 15.6% (CAGR) | — | — | — | — |
| F1: Raw momentum (score_method 'return') | 16.65% | -34.7% | 0.60 | 484 | +1.71 | +5.00 | 50% | 55% | +1.42 (-4.91 to +8.25) | 61.5% | +0.03 / +3.10 | -1.02 / -0.00 / +3.61 / +3.08 | +1.45 | -1.63 | -32 | **inconclusive** |
| F2: Traded-value weights (63 sessions), stock cap 15%, sector 40% | 22.38% | -31.5% | 0.84 | 570 | +7.44 | +10.73 | 55% | 60% | +7.14 (+2.83 to +12.77) | 99.9% | +5.73 / +8.72 | +8.60 / +8.58 / +6.67 / +4.73 | +7.04 | +1.56 | +53 | **inconclusive** |
| F3: Fifty names, buffer 100 | 9.95% | -33.2% | 0.43 | 437 | -4.99 | -1.70 | 45% | 54% | -5.28 (-10.29 to -2.14) | 0.1% | -2.03 / -8.98 | -6.03 / -6.50 / -2.94 / -5.67 | -5.17 | -0.10 | -79 | **reject** |

Benchmarks: SPY_TR 14.94% / -33.7% / 0.65 (CAGR / max DD / Sharpe, daily); equal-weight point-in-time S&P 500 11.65% / -27.6% / 0.54 (monthly; 503 of 504 members priced a month on average). Sharpe of SPY_TR on French daily RF, of the EW index on French monthly RF.

Verdict reasons: F1 inconclusive (bootstrap 61.5% < 90%, not ahead at every offset); F2 inconclusive (turnover > 15 pts higher); F3 reject (halves, bootstrap 0.1% < 90%, not ahead at every offset, not ahead at 20 bps).

Reading it:

- **F2 is far ahead on every measure except turnover.**
  - Primary sample: +3.79 pt a year (90% range +1.81 to +6.54), ahead in 100% of draws, both halves
    ahead (+1.29 and +6.46), ahead at all four offsets and at 20 bps, and max drawdown 2.3 pts better.
  - 2020+: +7.14 pt, ahead in 99.9% of draws.
  - It fails only rule 4, on turnover: +48 pts a year (+53 in 2020+) against the 15-pt limit, because
    resetting to traded-value weights each month trades more. Its verdict is therefore
    **inconclusive** in both samples, by the rule as written. The rule is not relaxed after the
    result.
  - At 20 bps the gap is still +3.72 pt (+7.04 in 2020+), so the extra trading costs little at these
    rates.
  - F2 is a size bet. On average about one holding sits at the 15% cap; for example TSLA in January
    2021 and NVDA in July 2024. Its gain since 2020 is largely the mega-cap leaders.
  - F2 beat SPY_TR by 3.5 pts a year (7.4 since 2020). The base trailed SPY_TR by 0.3 pt in the
    primary sample.
- **F1** (raw momentum) is ahead by +0.53 pt (+1.42 pt in 2020+) but ahead in only 61% of draws.
  Its max drawdown is 2.05 pts worse in the primary sample, just over the 2-pt limit, and it is
  behind at one offset (two in 2020+). **Inconclusive.**
- **F3** (fifty names) is **rejected** in both samples: −2.25 pt and −5.28 pt, ahead in 2.4% and
  0.1% of draws.
- **Benchmarks, primary sample:**
  - The cap-weighted S&P 500 (SPY_TR) returned 13.85% a year, and the equal-weight point-in-time
    S&P 500 11.98%, so cap weight led by 1.9 pts.
  - Against these the base returned +1.55 pt a year over the equal-weight index and −0.32 over SPY_TR.
    The base's 20-name equal-weight momentum beats its own equal-weight universe.
- **Not checked:**
  - Traded value as a size proxy against dated market caps (none in the store).
  - F2's liquidity and market impact at the 15% cap.
  - Whether F2's turnover can be lowered without new rules, for example by drifting weights between
    fills. That would be a new specification and is not tested here.

---

## Stage 4: F2 with lower turnover, against the live book's own rules (pre-registered 11 Nov 2026, before any run)

Owner, 10-11 Nov 2026: test a lower-turnover F2; track F2 as a shadow.

Why the comparison changes. Every test so far was judged against the book
that resets to equal weight each month. From the 30 Nov 2026 signal the live
book follows the owner's own rules instead (TRACK_RECORD_CONFIG): holdings
drift and winners run to 15%, a new buy is 5% of the account, and weights reset
to their targets at the March and September signals. Letting winners run is
itself a tilt toward the largest holdings, so part of F2's gain may already be
in the live rules.

- **L, the live rules over the whole sample.** The base with `hold_cap=0.15`
  (from the start), `buy_size=0.05`, `weight_reset_months=(3, 9)`; equal-weight
  targets.
- **F2d, size weights under the live rules.** L with F2's targets: 63-session
  mean traded value, stock cap 15%, sector cap 40%. Between resets weights
  drift, so trading is only the names that enter and leave plus trims above
  15%; at the March and September resets every holding goes to its traded-value
  target.

Verdicts by section 3.3 (CAGR gap, both halves, ≥ 90% of 2,000 block-bootstrap
draws, all four offsets, at 20 bps, max drawdown no more than 2 pts worse,
turnover no more than 15 pts a year higher), on the primary (Mar 2011 - Oct
2026) and 2020+ samples, for: L against the base; F2d against the base; and
**F2d against L, the decisive one** (is size-weighting worth it under the rules
the owner will actually run?). F2 from stage 3 is shown beside them, not
re-judged. Benchmarks as stage 3. No variant is added after a result is seen.

### Stage 4 results (11 Nov 2026)

Store at f953a4f, no extra file; base and F2 reused (a fresh base_o0_c10 run
matched store_v3 bit for bit); 16 new runs (L and F2d, four offsets, 10 and 20
bps); outputs in the session scratchpad prereg_runs/stage4 and stage4_vsL.

| 10 bps, offset mean | Mar 2011 - Oct 2026: CAGR / max DD / Sharpe / turnover a year | 2020 - Oct 2026 |
|---|---|---|
| Base (monthly reset) | 13.53% / −33.8% / 0.70 / 499% | 15.23% / −33.1% / 0.63 / 516% |
| L (the live rules from the start) | 13.53% / −34.1% / 0.70 / 473% | 15.32% / −33.3% / 0.62 / 482% |
| F2d (size targets under the live rules) | 14.54% / −32.8% / 0.74 / 491% | 17.34% / −32.4% / 0.69 / 498% |
| F2 (size targets, monthly reset; stage 3) | 17.32% / −31.5% / 0.83 / 547% | 22.38% / −31.5% / 0.84 / 570% |
| S&P 500 with dividends | 13.85% / −33.7% / 0.76 | 14.94% / −33.7% / 0.65 |

Verdicts (section 3.3, CAGR gap):

- **L vs base: inconclusive, no difference.** +0.00 pt a year (90% range −0.35
  to +0.44; ahead in 52.9% of draws); 2020+: +0.08. Turnover only 26 pts a year
  lower: most of the book's trading is names entering and leaving, not
  re-weighting. Paresh found the same in India (monthly 18.95% vs six-monthly
  18.67% a year, 2010-26, before tax).
- **F2d vs L (decisive): inconclusive.** +1.01 pt a year (−0.43 to +2.84;
  ahead in 87.8%, below the 90% bar; offsets +1.14 / +2.18 / +0.18 / +0.53;
  halves +0.22 / +1.84; +0.98 at 20 bps; drawdown 1.3 pts better; turnover 18
  pts a year higher, above the 15-pt limit). 2020+: +2.03 (ahead in 88.8%).
- **F2 vs L** (for reference): +3.79 pt a year, ahead in 100%, every offset;
  turnover +74 pts a year.

Reading. F2's gain does not survive the live rules intact: under drift with
six-monthly resets the size weighting adds about 1 pt a year (2 since 2020),
not 3.8. Most of F2's advantage comes from re-weighting every month toward the
names trading the most value, which in 2020-2026 were the mega-cap leaders;
letting the weights drift between March and September loses most of it. So the
choice is not "F2 or not" but "monthly size re-weighting (F2: +3.8 pts, more
trading, a monthly tilt to the biggest names) or the owner's six-monthly rule
(no gain from size weighting worth the name)". Neither passed. Not checked:
F2 with a monthly re-weight of held names only (a new specification), taxes
(no US tax model in this repository).

---

## Stage 5: inverse-volatility weights (pre-registered 11 Nov 2026, before any run)

Owner, 11 Nov 2026: "Did we tested inverse volatility weight?" Not until now.
The engine's existing option (`weight_method="Inverse Volatility"`: weights in
proportion to 1 / the standard deviation of daily log returns over the 63
sessions to the signal, then the 5% stock and 40% sector caps), unchanged:

- **IV**, against the base (monthly reset), stock cap 5% as the base. With 20
  names and a 5% cap, weights above 5% are cut, so IV can only move weight
  from volatile names to calmer ones below 5%.
- **IVd**, the same weights under the live rules (as L: winners run to 15%,
  buys 5%, resets in March and September to the inverse-volatility targets),
  against L.

Verdicts by section 3.3 on the CAGR gap, primary and 2020+ samples, as stage 4.
Expectation written before the run: lower return than equal weight, since
inverse-volatility weights lean away from the volatile leaders that F2 leaned
towards. No variant is added after a result is seen.

### Stage 5 result, and a follow-up written after it (11 Nov 2026)

**IV and IVd are degenerate: identical to the base and to L.** The spec's
reasoning was wrong: with 20 names the weights sum to 100%, so a 5% cap
forces every name to exactly 5% whatever its volatility. IV equals the base
to the last digit (CAGR 13.53%, 2020+ 15.23%); IVd equals L. The report's
"pass" for IV was an artefact (gaps of about 1e-17 read as "ahead"); the
verdict now requires a gap above 1e-9 (`research_prereg.EPS`). This makes no
other verdict change: every earlier gap is far from zero. The same holds on
the website: the Backtest page's "Inverse Volatility" weighting changes
nothing at 20 holdings and a 5% cap.

**Follow-up, specified after seeing that IV is degenerate (which says
nothing about how inverse-volatility weights perform):**

- **IV15**: inverse-volatility weights with the stock cap at 15% (F2's cap),
  sector cap 40%, monthly reset, against the base.
- **IV15d**: the same targets under the live rules, against L.

Verdicts by section 3.3, both samples. Labelled a follow-up in every report.

### Stage 5 follow-up results (11 Nov 2026)

16 runs (IV15, IV15d; four offsets; 10 and 20 bps), store at dd5d09d.

| 10 bps, offset mean | Mar 2011 - Oct 2026: CAGR / max DD / Sharpe | 2020 - Oct 2026 |
|---|---|---|
| Base (equal weight, monthly reset) | 13.53% / −33.8% / 0.70 | 15.23% / −33.1% / 0.63 |
| L (equal weight, live rules) | 13.53% / −34.1% / 0.70 | 15.32% / −33.3% / 0.62 |
| IV15 (inverse vol, cap 15%, monthly reset) | 12.13% / −33.8% / 0.68 | 12.25% / −33.0% / 0.55 |
| IV15d (inverse vol, cap 15%, live rules) | 13.13% / −34.4% / 0.70 | 13.93% / −33.5% / 0.59 |

- **IV15 vs base: reject** (−1.40 pts a year, 90% range −3.58 to +0.16; ahead in
  6.5% of draws; behind at every offset; 2020+: −2.99, reject).
- **IV15d vs L: inconclusive** (−0.40, −2.10 to +0.59; ahead in 26.6%;
  2020+: −1.39, ahead in 20.3%).

As expected before the run: weighting toward the calmer names moves money away
from the volatile leaders that carried the book. No drawdown was saved (max
drawdown unchanged within 0.6 pt).

---

## Stage 6: the S&P 500 Momentum index's method (pre-registered 11 Nov 2026, before any run)

Owner, 11 Nov 2026: yes to rebuilding the S&P 500 Momentum index's method and
judging it against the book, F2 and SPY. The index's rules as I recall them
(not re-read from S&P DJI's methodology in this session):

- **Score:** the 12-month price change to one month before the reference date
  (12-1), divided by the standard deviation of daily returns over those 12
  months; z-scored across the eligible S&P 500 members, winsorised at ±3.
- **Selection:** 100 names: the top 80 by score, then current members ranked
  81-120, then the next-highest until 100.
- **Weights:** size × score factor, factor 1 + z for z > 0 and 1 / (1 − z) for
  z < 0; each name capped at the lesser of 9% and 3 × its size weight in the
  universe, excess spread pro rata.
- **Rebalance:** reference dates the last session of February and August;
  effective at the close of the third Friday of March and September; weights
  drift in between.

Our replication (`scripts/research_spmo.py`), written now:

- **SPMO-R:** the rules above on the point-in-time S&P 500 from 2010, size =
  63-session mean traded value (no dated market caps; F2's proxy), cost 10 bps
  a round trip on turnover, total-return closes.
- **Check of the replication, before judging it:** monthly returns against
  the real Invesco S&P 500 Momentum ETF (SPMO, total return from Yahoo, from
  its Oct 2015 launch): correlation and tracking difference. A correlation
  below 0.90 means the replication is not the index and its verdict is not
  reported as the index's.
- **Judged against:** L (the live book under the owner's rules, offset mean),
  F2 and SPY with dividends, on Mar 2011 - Oct 2026 and 2020+: CAGR, max
  drawdown, Sharpe, halves and the 2,000-draw block bootstrap of the CAGR gap
  (paired, seed 20261110). No offsets: the index has one schedule.
- **Verdict vs L** by section 3.3 where it applies (both halves, ≥ 90% of
  draws, max drawdown no more than 2 pts worse, ahead at 20 bps); turnover is
  reported, not a pass rule, since the index trades twice a year.

### Stage 6 results (11 Nov 2026)

**The replication is the index.** Monthly returns of SPMO-R against the real
SPMO ETF (Yahoo, total return), Dec 2015 - Nov 2026, 132 months: correlation
0.958 (bar 0.90), CAGR 16.35% vs 16.90%, tracking error 6.5% a year, mean
difference +0.1 pt a year. Remaining gap: traded value instead of market cap,
and our membership and prices.

| 10 bps | Mar 2011 - Oct 2026: CAGR / max DD / Sharpe | 2020 - Oct 2026 |
|---|---|---|
| SPMO-R (index method) | 15.43% / −32.1% / 0.72 | 20.01% / −32.1% / 0.73 |
| L (live book, live rules; offset mean) | 13.53% / −34.1% / 0.70 | 15.32% / −33.3% / 0.62 |
| F2 (20 names, size-weighted monthly) | 17.32% / −31.5% / 0.83 | 22.38% / −31.5% / 0.84 |
| SPY with dividends | 13.85% / −33.7% / 0.76 | 14.94% / −33.7% / 0.65 |

- **SPMO-R vs L: inconclusive.** +1.90 pts a year (90% range −4.17 to
  +9.71; ahead in 75.9% of draws); halves −1.64 / +5.68 (behind in 2011-2018);
  max drawdown 2.0 pts better; +2.30 at 20 bps. 2020+: +4.69 (ahead in 77.8%).
- **SPMO-R vs F2:** −1.89 pts a year (ahead in 37.8%); behind in both halves.
- **SPMO-R vs SPY:** +1.58 pts a year (ahead in 78.5%); halves −1.21 / +4.60.

Reading. The index method beats the live book and SPY, but only in the second
half of the sample (2019-2026); in 2011-2018 it was behind both. Everything
that has worked in the US in this sample (F2, the index, the index's own ETF)
tilts momentum toward the largest stocks, and it worked when the largest stocks
led. That is one regime, not yet a rule. F2 stays the strongest candidate on
the evidence here; the index method is the version with a public, independent
track record (SPMO, from Oct 2015) that matches ours.

## Note: the data basis changed on 25 Dec 2026

The results above are as run and are not restated. Since then 25 spin-off, split and
stock-dividend days and eight dividend records were corrected
(`docs/DATA_CORRECTNESS.md`, "Older spin-off days"), so a rerun will not
reproduce them exactly. Only the base book was rerun both ways (store alone, 10 bps, to 30 Nov
2026), at the four start offsets:

| Offset | CAGR before | CAGR after | Max drawdown, both |
|---|---|---|---|
| 0 | 13.45% | 13.49% | -27.8% |
| 5 | 13.29% | 13.29% | -33.6% |
| 10 | 12.03% | 12.04% | -40.9% |
| 15 | 12.81% | 12.81% | -32.8% |

The candidates were not rerun: no verdict was re-tested on the new basis.

Later the same day PARA (S&P 500, Feb 2022 - Jul 2025) was pointed at Paramount's
own history; the store's PARA is another company. The base book, before and after
that change: 13.46% to 13.47%, 13.27% to 13.23%, 12.01% to 12.11%, 12.78% to 12.79%
a year at offsets 0, 5, 10, 15; drawdowns unchanged. (Years counted by calendar days,
so the "before" differs by up to 0.03 from the table.)

## Stage 7: stocks pinned by a cash deal (written 25 Dec 2026, before any return was computed)

Why. AES was in the live book from its announced $15.00 cash buyout to the day it
closed: a small steady rise divided by almost no volatility is a high score. Owner
(25 Dec): "Need to have solution for such cases".

Rule P. At a signal, a stock is not eligible (not bought, and sold if held) when the
annualised standard deviation of its last 42 daily returns (closes with dividends,
sample deviation x sqrt 252) is below 5%. Data to the signal's close only. Scores and
the pool they are standardised over do not change.

How the numbers were chosen: on identification alone, over 96,264 S&P 500
member-months, Dec 2010 - Dec 2026. Below 5% on 42 sessions there are 141, in 47
names; every one but Kellanova's and PTC's left the index's prices within 400 days or
was in a known deal, and Kellanova was awaiting Mars. The owner's suggestions, tested the same way: a floor of
12% on 63 sessions flags 1,626 months of 212 ordinary companies (10%: 299 months, 91
companies); a 3-month return of 5% is met by 39 of 143 deal months, so it misses them.

Test. Rule P on and off, base configuration, 10 bps, four start offsets, 2011 to the last
complete month. This is a defect repair, not a search for return: it is adopted unless
the mean yearly return falls by more than 0.5 points or the mean maximum drawdown is
more than 2 points deeper. One rule, one threshold, one run.

If adopted it applies from the 31 Dec 2026 signal; frozen months are not restated.

### Result (25 Dec 2026)

Base, 10 bps, yearly return without and with Rule P, by start offset:

| Offset | Off | On |
|---|---|---|
| 0 | 13.47% | 13.67% |
| 5 | 13.23% | 13.28% |
| 10 | 12.11% | 12.29% |
| 15 | 12.79% | 12.79% |
| Mean | 12.90% | 13.01% |

Mean maximum drawdown: -33.76% off, -33.66% on. The bar is passed, so the rule is
adopted. The difference is too small to be evidence of extra return.

PTC: a $205 cash offer from Schneider Electric announced 5 Oct 2026, seen in search
results only. So every one of the 47 names was in a deal or left; the weakest evidence is
PTC's. Limit: the rule needs about two months of pinned prices, so it acts late (AES would
have been flagged from the end of June 2026; May read 5.09%).

## Stage 8: a cut-off at the median rise (written 25 Dec 2026, before any run)

Owner (25 Dec): "We can take median return of ROC for all positive rate of change stocks
for cut off (just one idea to test, if it helps)".

Rule. At each signal, over a window W, take the index members whose return (closes with
dividends) is above zero. The cut-off is the median of those returns. A stock below it is
not eligible: not bought, and sold if held. Scores do not change. The owner named no window,
so three are run: R3, R6 and R12 (63, 126 and 252 sessions). A stock without a full window is
not eligible.

Test. Base = the prereg base with Rule P on (stage 7). Offsets 0/5/10/15, 10 and 20 bps,
the primary sample, verdicts by section 3.3 (kind: selection, CAGR gap). Three variants are
three chances to be lucky; a single pass among them is a candidate, not a finding.

Second question, on identification: does the cut-off catch takeovers as well as Rule P does?
Counted on the 141 pinned member-months of stage 7: how many fall below the cut-off, and how
many ordinary qualified stocks it removes with them.

### Result (25 Dec 2026): not adopted

2 Mar 2011 - 30 Nov 2026, 10 bps, mean of four offsets. Base (with Rule P) 13.15% a year,
maximum drawdown -33.7%.

| Window | Gap a year (90% range) | Ahead in draws | Halves | By offset | Drawdown gap | Turnover gap | At 20 bps | Verdict |
|---|---|---|---|---|---|---|---|---|
| R3 | +0.21 (-0.50 to +0.86) | 68.0% | +0.98 / -0.58 | +0.20 +0.05 +0.43 +0.17 | +0.75 | +32 | +0.17 | inconclusive |
| R6 | +0.18 (-0.15 to +0.60) | 82.2% | -0.16 / +0.54 | +0.38 -0.59 +0.41 +0.53 | +1.03 | -5 | +0.19 | inconclusive |
| R12 | -0.24 (-1.09 to +0.44) | 25.1% | -0.02 / -0.47 | +0.19 -0.57 -0.43 -0.17 | +1.17 | -17 | -0.22 | reject |

As a takeover filter it is worse than Rule P. Of 134 month-ends when a pinned stock
passed the two trend filters, the cut-off removes 110 (R3), 52 (R6) or 34 (R12), and with
them half of all ordinary qualified stocks (26,080 of 51,681 for R3). It would have caught AES on R3 but
passes PTC today: the jump on the announcement keeps its 3-month return at +43%.

## Stage 9: two repairs to the book's mechanics (written 25 Dec 2026, before either was run)

Owner (25 Dec): "use your recommendations for all five questions". Counted first, under the
live weighting rule, 2011 - Nov 2026, four offsets, about 1,580 buys a run: 2 to 6 buys a run
get under 1% of the account (ADI got 0% on 2 Mar 2026; the technology cap was full); and 5 to
8 a run sell a holding with no price on the signal date, of which one in all four runs was a
gap that later filled (ALTR, 22 Jan 2016). The rest had stopped trading.

Rule M (smallest buy). Between resets, a new buy that cash or its sector's room would leave
under 1% of the account is not made. When cash is what is short, the lowest-ranked buy is
dropped first, so that the better-ranked ones get more. The money stays in cash.

Rule G (gap). A holding with no close on the signal date, whose last close is 5 sessions old
or less and which has no row in data/delistings.csv, is judged on its last close instead of
being sold. It must still be in the index and pass every other rule. A stock that is not held
is still not bought without a price.

Test. Each on and off, live weighting rule, Rule P on, 10 bps, offsets 0/5/10/15. These are
repairs, not a search for return: each is adopted unless the mean yearly return falls by more
than 0.5 points or the mean maximum drawdown is more than 2 points deeper. One run each.

Known cost of Rule G, stated before the run: in a replay, a company bought out within 5
sessions of a signal and still on that day's list is kept as cash one more month, where the
old rule sold it. Live, data/delistings.csv settles such a case.

If adopted they apply from the 31 Dec 2026 signal; frozen months are not restated.

### Result (25 Dec 2026): both adopted

Yearly return, live weighting rule, by start offset:

| Offset | Off | Rule M | Rule G | Both |
|---|---|---|---|---|
| 0 | 13.610% | 13.621% | 13.610% | 13.621% |
| 5 | 13.479% | 13.465% | 13.479% | 13.465% |
| 10 | 12.551% | 12.559% | 12.561% | 12.569% |
| 15 | 12.759% | 12.807% | 12.754% | 12.803% |
| Mean | 13.100% | 13.113% | 13.101% | 13.115% |

Maximum drawdown is the same in every run. Under Rule M no buy is under 1% (17 across the
four runs without it). The differences are not evidence of extra return.

Two corrections to what was written above. (1) The ALTR case was not a gap: Intel's purchase
closed on 28 Dec 2015 and another company took the ticker later, so the history holds no true
gap on a signal date. (2) Rule G's first run did nothing, because the score also needs a price
on the signal date; the figures here are from the run after that was fixed.

So Rule G has not been shown to help. In the history it only did what was named as its cost:
three buyouts (PGN 2012, LO 2015, NLSN 2022) stayed one month longer, as cash. It is
insurance for a hole in our prices on a live signal date, where the old rule would tell the
owner to sell a sound stock.

## Note, 25 Dec 2026: the lists behind these results

Every result above at offset 0 was run on S&P 500 lists that were a month old in 49 of 204 months
(docs/DATA_CORRECTNESS.md, "The S&P 500's lists checked against Wikipedia"). On the right lists the
live rules at offset 0 return 13.33% a year, not 13.62%; offsets 5, 10 and 15 do not change. Stages 1 to 4 were rerun the same day (below); stages 5 to 9 were not.

### Rerun on the right lists (25 Dec 2026)

Same scripts and rules, the store at 12c400c, 2011-03-02 to 2026-11-30 (one month more than the
first runs, and that month was -7.4% for the live book), offset means, 10 bps.

| | First run: gap to the base | Rerun: gap to the base | Verdict 2011-2026 | Verdict 2020-2026 |
|---|---|---|---|---|
| Base (yearly return) | 13.53% | 12.96% | | |
| S1 | +0.69 pt | +0.45 pt | inconclusive (same) | inconclusive (same) |
| S2 (Sharpe) | +0.069 | +0.072 | **pass** (same) | **pass** (same) |
| S3 (Sharpe) | +0.105 | +0.112 | inconclusive (same) | inconclusive (same) |
| S4 | -0.04 pt | -0.08 pt | reject (same) | reject (was inconclusive) |
| S5 | mechanical | mechanical | pass (same) | pass (same) |
| S6 | -1.41 pt | -1.25 pt | reject (same) | inconclusive (was reject) |
| S7 | +0.01 pt | -0.01 pt | inconclusive (same) | inconclusive (same) |
| C1 (Sharpe) | +0.080 | +0.073 | inconclusive (same) | inconclusive (same) |
| C2 | -0.70 pt | -0.76 pt | reject (same) | inconclusive (same) |
| Stage 2: S1+S3+S5, out of sample | +1.16 pt | +1.55 pt | inconclusive (same choice) | |
| F1 | +0.53 pt | +0.37 pt | inconclusive (same) | inconclusive |
| F2 | +3.79 pt | +3.96 pt | inconclusive: turnover +48 (same) | inconclusive |
| F3 | -2.25 pt | -1.95 pt | reject (same) | reject |
| L, the live rules | +0.00 pt | +0.03 pt | inconclusive (same) | inconclusive (same) |
| F2d | +1.01 pt over L | +0.96 pt over L | inconclusive (against the base) | inconclusive (against the base) |

No verdict on the main sample changes. What does change is the level: the base returns 12.96% a
year and the live rules 12.99%, against 13.55% for the S&P 500 with dividends over the same days
(first run: 13.53% against 13.85%). Before tax, on this history, the live rules trail the index
fund by about half a point a year, with a similar worst fall (-34.1% against -33.7%). 20 bps gaps
and the halves are in the runs' reports and agree with the table.

---

## Stage 10: published long-only strategies, as published, and their combinations (written 25 Dec 2026, before any run)

Owner, 25 Dec 2026: "I would suggest different Backtest combinations for long only portfolio", then "Let's have
multiple strategies tested based on research papers, books, blogs etc". Stages 1 to 9 bolted ideas onto the live
book (20 names, equal weight, our score and filters). This stage runs other people's strategies with their own
ranking, number of stocks and weights. Script: `scripts/research_published.py`.

**Common to all.** Point-in-time S&P 500 members; closes with dividends; signal at the month's last session less
0, 5, 10 or 15 sessions, fill at the next close; 10 bps a round trip, 20 bps beside it; long-only, no leverage;
first fill and end date as stage 1. A quarterly strategy signals in February, May, August and November. A name needs
90% of its look-back priced and a close within five sessions. "Size" is the 63-session mean traded value (no dated
market caps in the store); a size-weighted name is capped at 15%. Months are 21 sessions, a year 252. A name whose
prices stop is held at its last price to the next rebalance. Money not in stocks earns nothing, except in DM.

**Where each rule comes from:** [doc] = checked earlier in this file or RESEARCH_FILTERS.md; [read] = read on
25 Dec 2026; [memory] = not re-read (Alpha Architect and S&P refused automated reading). What is ours is said.

| | Strategy | Rule as run |
|---|---|---|
| JT | Jegadeesh & Titman 1993, in today's usual 12-1 form [memory] | 12-month return to a month ago; top tenth; equal weight; monthly |
| JTV | The same, weighted by size, as French's portfolios are [memory] | as JT, size weights |
| GH | George & Hwang 2004, 52-week high [memory] | close / highest close of 252 sessions; top 30%; equal weight; six monthly tranches, each held six months |
| NM | Novy-Marx 2012 [doc C20: horizon; portfolio memory] | return from 12 to 7 months ago (252 to 126 sessions); top fifth; size weights; monthly |
| RM | Blitz, Huij & Martens 2011, residual momentum [doc C01] | S1's residual score alone; top tenth; equal weight; monthly |
| QM | Gray & Vogel 2016, *Quantitative Momentum* [memory] | top tenth by 12-1 return, then the smoother half by information discreteness; equal weight; quarterly |
| CL | Clenow 2015, *Stocks on the Move* [doc; the book was not read] | annualised slope of a 90-session log regression x R-squared; not below the 100-session average, no one-day move over 15% in 90 sessions; top fifth, bought from the top until the money runs out, each sized at 0.1% / average daily move (20 sessions, closes only); no new names while the S&P 500 is under its 200-session average. Monthly here, weekly in the book |
| CF | Blitz & van Vliet 2018, the Conservative Formula [read, search summary: 1,000 largest, calmer 500 by three-year volatility, best 100, equal weight, quarterly] | the calmer half by 756-session volatility (at least 90% of it, else of what is on file from 504), then the best 50 by 12-1 return. **No net payout yield in the store, so one of its three legs is missing** |
| LV | S&P 500 Low Volatility index [memory] | 100 lowest by 252-session volatility; weights 1 / volatility; quarterly |
| TF | Han, Zhou & Zhu 2016, trend factor [doc C19, search summary] | each month regress the members' returns on moving averages / price (3, 5, 10, 20, 50, 100, 200, 400 sessions) a month earlier; forecast = the mean of the last 12 months' coefficients (at least 6) x today's averages; top fifth; equal weight; monthly. The paper's longer averages need history we lack |
| MAD | Avramov, Kaplanski & Subrahmanyam 2021 [doc C18] | 21- / 200-session average; top tenth; equal weight; monthly |
| SEC | Faber 2010 sector rotation [read: Quantpedia] | the three GICS sectors with the best 12-month return, a third each, size weights inside; monthly. The page uses ten sector ETFs; ours are built from members, with today's sector labels |
| TSM | Time-series momentum in stocks: Lim, Wang & Yao 2018 [doc C09] | every member whose 12-month return beats T-bills; equal weight; monthly |
| DM | Antonacci 2014, dual momentum's two tests, on stocks [read: summary] | JT while the S&P 500's 12-month return beats T-bills, else T-bills. The book rotates indices; this is our adaptation |
| FL | Foltice & Langer 2015 [read: CXO Advisory] | 8 best by six-month return; equal weight; replaced twice a year (May and November signals). They tested NYSE stocks, 5 to 8 names |
| JTM | Momentum then minimum variance, after Keller, Butler & Kipnis 2015 [read: summary; theirs is on asset classes] | JT's names, long-only minimum-variance weights (Ledoit-Wolf covariance, 252 sessions), 15% cap; monthly |

**Not run, and why:** seasonality (Heston & Sadka; Keloharju et al.) needs up to 20 years of history before 2011;
the store has three. Earnings, value and quality strategies need dated fundamentals. Antonacci's own index rotation
needs foreign and bond indices and is not a stock portfolio.

**Checks before the results are read:** LV against the real ETF (SPLV) and JTV against the real momentum ETF (MTUM), monthly
returns from Yahoo; LV's correlation must be 0.95 or its row is not reported as the index's. MTUM's method differs,
so its figure is only shown. Scrambling every price after the signal must leave the targets unchanged.

### Part A: each strategy against the live rules (L)

Samples and bootstrap as section 3. **Better than the live book** needs all of: ahead on CAGR in both halves; ahead
in at least 90% of draws; ahead at all four offsets; ahead at 20 bps; max drawdown no more than 2 points worse.
Turnover is reported, not judged: these trade on different calendars, and the 20 bps run charges for it. (This is
softer than section 3.3, under which F2 failed on turnover alone; F2 is shown beside them, by this rule, so the two
are not confused.) **Reject** and **inconclusive** as section 3.3. Because 16 are tried at once, the best gap is
also held against luck: White's reality check (the largest of the 16 re-centred bootstrap gaps); a p-value above
0.10 means "best of 16 could be luck", whatever its own row says. The same is reported against the S&P 500 with
dividends, since a book that beats ours but not an index fund is not worth trading.

### Part B: half and half

Every single strategy of part A plus L, and every pair of them at half the money each, set back to half every month
(costs charged on the drift): 17 + 136 = 153 books. Chosen on 2011-2019 only: the highest CAGR among those whose max
drawdown is no more than 2 points worse than L's then. Judged once on 2020 onward by stage 2's rule, against L.
The rank correlation of all 153 between the two periods is reported: near zero means that choosing by past return
does not work here, however good the chosen one looks. The deflated Sharpe ratio counts 153 + the 48 of stage 2 + 20
others tried. F2 and the S&P 500 Momentum index method are left out of the choice and shown beside it: their results
on the whole period are already known.

**Expected, written now:** equal-weight decile books near the equal-weight S&P 500 (about 12%); size-weighted ones
higher, because the largest companies led; LV and CF calmer and lower; FL erratic; no reality check under 0.10.
Nothing goes live from this stage. No strategy, pair or rule is added after a result is seen.

### Stage 10 results (25 Dec 2026)

128 runs of the 16 strategies (four start dates, two costs), and L, base and F2 rerun on the same store.

**Checks.** LV against SPLV, 185 months: correlation 0.995, 10.8% a year against 10.1% (the fund charges a fee).
JTV against MTUM, 162 months: 0.89, 17.7% against 14.0%; another method, as said. Prices after the signal do not
change any strategy's targets (`tests/test_research_published.py`). 5 Nov 2026 (JTV -14%, FL -17%) is real: ten
chip and storage stocks fell 10-22% on a day the S&P 500 lost 4.4%.

**2 Mar 2011 to 30 Nov 2026, 10 bps, mean of four start dates:**

| | A year | Max DD | Sharpe | Names | Turnover | vs L (90% range) | Ahead of L | H1 / H2 | vs S&P 500 | Against L |
|---|---|---|---|---|---|---|---|---|---|---|
| FL | 19.60% | -58.2% | 0.66 | 8 | 178% | +6.59 (-0.3 to +19.4) | 94% | +8.7 / +4.4 | +6.04 | inconclusive |
| F2 | 16.94% | -31.5% | 0.81 | 20 | 547% | +3.93 (+2.1 to +6.6) | 100% | +1.3 / +6.7 | +3.39 | better |
| JTV | 15.60% | -46.2% | 0.60 | 50 | 364% | +2.59 (-3.6 to +12.5) | 81% | +0.7 / +4.5 | +2.04 | inconclusive |
| **S&P 500 with dividends** | 13.55% | -33.7% | 0.73 | | | | | | | |
| **L, the live rules** | 13.01% | -34.1% | 0.67 | 20 | 473% | | | | -0.55 | |
| RM | 12.67% | -37.4% | 0.61 | 49 | 385% | -0.33 (-4.3 to +3.4) | 44% | -0.1 / -0.5 | -0.88 | reject |
| JT | 12.63% | -37.2% | 0.58 | 50 | 377% | -0.38 (-4.2 to +4.1) | 46% | -0.7 / -0.1 | -0.93 | reject |
| NM | 12.23% | -38.9% | 0.53 | 100 | 395% | -0.78 (-6.9 to +7.0) | 50% | -1.6 / +0.1 | -1.33 | inconclusive |
| MAD | 11.93% | -36.2% | 0.57 | 50 | 414% | -1.08 (-4.0 to +2.2) | 31% | +0.1 / -2.3 | -1.63 | inconclusive |
| CF | 11.86% | -34.9% | 0.68 | 50 | 188% | -1.15 (-6.9 to +2.8) | 25% | +1.0 / -3.4 | -1.70 | inconclusive |
| SEC | 11.84% | -33.7% | 0.59 | 127 | 325% | -1.17 (-6.7 to +4.2) | 35% | -4.8 / +2.7 | -1.71 | inconclusive |
| GH | 11.75% | -36.8% | 0.68 | 315 | 121% | -1.25 (-6.1 to +2.0) | 20% | +0.5 / -3.1 | -1.80 | reject |
| TSM | 11.70% | -37.0% | 0.66 | 330 | 183% | -1.31 (-6.3 to +2.2) | 22% | -0.1 / -2.5 | -1.86 | reject |
| LV | 11.08% | -35.5% | 0.71 | 100 | 64% | -1.93 (-8.5 to +2.2) | 17% | +1.5 / -5.4 | -2.48 | reject |
| QM | 10.35% | -40.2% | 0.47 | 25 | 245% | -2.66 (-7.1 to +2.6) | 22% | -2.1 / -3.2 | -3.20 | reject |
| DM | 9.54% | -41.6% | 0.47 | 44 | 358% | -3.47 (-7.8 to +1.2) | 12% | -3.0 / -4.0 | -4.02 | reject |
| TF | 9.06% | -38.3% | 0.45 | 99 | 763% | -3.95 (-10.0 to +1.2) | 10% | -2.2 / -5.7 | -4.49 | reject |
| CL | 8.61% | -33.8% | 0.45 | 12 | 473% | -4.40 (-9.3 to -0.4) | 4% | -2.3 / -6.5 | -4.94 | reject |
| JTM | 8.48% | -36.5% | 0.48 | 19 | 632% | -4.53 (-10.1 to -0.7) | 2% | -0.5 / -8.6 | -5.08 | reject |

**2020 onward:**

| | A year | Max DD | Sharpe | Names | Turnover | vs L (90% range) | Ahead of L | H1 / H2 | vs S&P 500 | Against L |
|---|---|---|---|---|---|---|---|---|---|---|
| F2 | 21.41% | -31.5% | 0.80 | 20 | 547% | +7.31 (+3.5 to +12.5) | 100% | +6.3 / +8.4 | +7.17 | better |
| JTV | 18.98% | -46.2% | 0.59 | 50 | 364% | +4.88 (-8.6 to +25.8) | 76% | +1.0 / +9.2 | +4.73 | inconclusive |
| FL | 18.95% | -58.2% | 0.55 | 8 | 178% | +4.85 (-8.6 to +32.5) | 80% | +2.6 / +7.4 | +4.71 | inconclusive |
| SEC | 16.83% | -33.7% | 0.67 | 127 | 325% | +2.73 (-9.5 to +12.9) | 65% | +4.7 / +0.5 | +2.58 | inconclusive |
| JT | 14.29% | -36.9% | 0.52 | 50 | 377% | +0.18 (-7.8 to +8.8) | 54% | +0.5 / -0.2 | +0.04 | inconclusive |
| **S&P 500 with dividends** | 14.25% | -33.7% | 0.62 | | | | | | | |
| **L, the live rules** | 14.10% | -33.4% | 0.57 | 20 | 473% | | | | -0.15 | |
| RM | 13.40% | -37.4% | 0.51 | 49 | 385% | -0.70 (-8.3 to +6.8) | 43% | +0.7 / -2.4 | -0.84 | inconclusive |
| NM | 13.24% | -38.9% | 0.47 | 100 | 395% | -0.86 (-14.1 to +14.4) | 53% | -2.0 / +0.3 | -1.00 | inconclusive |
| MAD | 11.91% | -36.2% | 0.46 | 50 | 414% | -2.19 (-7.9 to +4.0) | 31% | +0.9 / -5.6 | -2.33 | inconclusive |
| DM | 10.95% | -36.1% | 0.43 | 44 | 358% | -3.15 (-11.9 to +5.5) | 31% | -5.2 / -0.9 | -3.30 | reject |
| TSM | 10.93% | -37.0% | 0.49 | 330 | 183% | -3.17 (-13.4 to +4.0) | 21% | -0.6 / -6.1 | -3.31 | reject |
| QM | 10.28% | -40.2% | 0.38 | 25 | 245% | -3.82 (-13.3 to +6.7) | 30% | -1.6 / -6.3 | -3.97 | reject |
| GH | 10.02% | -36.8% | 0.45 | 315 | 121% | -4.08 (-14.5 to +2.1) | 12% | -1.6 / -6.9 | -4.22 | reject |
| CF | 10.01% | -34.9% | 0.45 | 50 | 188% | -4.09 (-17.7 to +3.7) | 15% | -1.8 / -6.7 | -4.24 | reject |
| CL | 8.42% | -27.9% | 0.36 | 12 | 473% | -5.68 (-15.0 to +1.6) | 10% | +2.5 / -14.3 | -5.82 | reject |
| TF | 7.27% | -38.3% | 0.29 | 99 | 763% | -6.83 (-18.2 to +2.3) | 11% | -3.8 / -10.2 | -6.97 | reject |
| LV | 7.18% | -35.5% | 0.32 | 100 | 64% | -6.92 (-20.8 to +0.7) | 6% | -2.6 / -11.7 | -7.07 | reject |
| JTM | 4.91% | -36.0% | 0.19 | 19 | 632% | -9.19 (-21.1 to -1.4) | 3% | -11.3 / -6.8 | -9.33 | reject |

Best of 16 against luck (reality check): FL, p = 0.34 against L and 0.38 against the S&P 500; 2020 onward JTV,
0.79 and 0.78.

**Part A.** None of the 16 is better than the live rules by the rule set above. Fourteen returned less than L over
the whole period, and less than the S&P 500. The two that returned more:

- **FL** (eight stocks): +6.6 points a year, and a fall of 58%. It fails on drawdown alone. Eight stocks, one
  sample; the luck check says one in three.
- **JTV** (momentum weighted by size): +2.6 points and a fall of 46%, ahead in 81% of draws.

JT and JTV hold the same 50 stocks; size weights add 3.0 points. F2 and base rank the same way; size weights add 4.0.
But NM is size-weighted too and trails, so size weights are not enough alone. **F2 reads "better" here only because
this stage does not judge turnover; its figures were known before, and it is still ahead of the S&P 500 in 88% of
draws, not 90%.**

**Part B.** Of 153 books, 67 kept within the drawdown limit in 2011-2019. The choice was LV + FL: 17.5% a year
against L's 12.2% then. From 2020: 14.9% against 14.1% for L (S&P 500 14.25%), Sharpe 0.56 against 0.57, ahead in
62% of draws, behind at two of four start dates, 32nd of 153. **Fails.** Its deflated Sharpe of 0.98 (221 tried)
says 2011-2019 was not luck by that measure; it still did not carry over. Rank correlation of the 153 between the
periods: 0.25 on return, **0.00 on Sharpe**: which combination looked best before 2020 said nothing about risk-adjusted
return after it.

**Against what was expected.** Right: equal-weight books near 12%, LV calmer in name and lower, no reality check
under 0.10. Wrong: LV fell 35.5%, no less than the index.

**Reading.** There is no published price-only rule here to replace the live book with, alone or in pairs. The one
lead stays F2, tracked monthly from January 2027 (TODO B69).

**Known weaknesses, left as registered.** CL has no cap: with a takeover target pinned in price it once held 53% in
one stock (CPGX, May 2016), and it held 89% in stocks on average. CF lacks its payout leg, so its result is not the
Conservative Formula's. QM, GH and JTV rules are from memory. Sector labels are today's. S&P 500 only.

**Correction, 25 Dec 2026 (same day).** BB&T, Ingersoll-Rand and DuPont were priced as other companies in the S&P 500's
past (DATA_CORRECTNESS.md, B71). All 128 runs and L, base and F2 were rerun on the corrected lists: FL 19.69% (was 19.60%),
F2 16.95% (16.94%), JTV 15.54% (15.60%), L 13.02% (13.01%); no other row moves by more than 0.08 points. No verdict
against L changes; the choice of part B is the same and fails the same way (+0.81 points, 62% of draws). Reality
check: 0.33 against L, 0.37 against the S&P 500. The tables above are the first run's.

## Stage 11: published value, quality and earnings strategies (written 25 Dec 2026, before any run)

Owner, 25 Dec 2026: "Find a data source for earnings and valuation, then test those". Stage 10 left these out because
the store held prices only. Scripts: `scripts/sync_fundamentals.py` (data), `scripts/fundamental_panel.py` (what was
known when), `scripts/research_fundamental.py` (strategies). Only coverage and market values have been looked at so
far; no return of any of these strategies has been computed.

### The source

The SEC's XBRL API (data.sec.gov): the figures US companies file, public domain, free, each with its filing date.
`data/member_ciks.csv` ties 822 stored symbols to 836 filers.

- **No look-ahead.** At a signal, a company's row holds only what was filed before that day; later restatements
  are not seen. Results are announced days before the filing, so the test learns them late, never early.
- **Flows** are the last twelve months: the year, or four quarters, or last year plus this year to date less the same
  part of last year. A figure for a period older than 200 days counts as missing.
- **Market value** is close x diluted shares, splits undone. Where that falls below 85% of the public float in the
  company's annual reports (outsiders' shares, in dollars, which cannot exceed the whole), it is rebuilt from the float
  carried by price. This is needed for share classes, for counts filed in thousands, and for companies that have left
  the market, whose stored closes include their dividends. The float figure used may have been filed later than the
  signal; it repairs the scale of a price, and says nothing about returns to come.
- **Checked before any run.** Of the members, 98% have market value and earnings from February 2012 (99% later), 86% an
  earnings surprise (95% from 2014), 96% operating income. Gross profit covers 66% of non-financial members in 2012 and 73% now, so GP and GV
  rank those only. Market value against Nasdaq's of 24 Dec 2026: median 1.01, 90% of 483 members within 5%. Against
  the public float in 7,900 company-years: a steady median of 1.01-1.03 every year, as a float of nearly all shares should
  give; 51 values rebuilt in August 2011, 7-10 a year now. Without the rebuild, 28% of the companies that later left the
  market were valued too low in 2011: a test that skipped this check would have seen them as expensive or tiny.
- **Not checked:** single figures against the filings themselves (www.sec.gov refuses automated reading), beyond seven
  well-known companies' annual figures, which agree with memory. Buybacks and share issues with no tag count as nil.

### The strategies

Common to all: as stage 10 (point-in-time S&P 500, four start offsets, fills at the next close, 10 and 20 bps, long-only,
no leverage), except the start: first signal February 2012, because an earnings surprise needs three years of quarters
and small filers began in 2011. "Held a year" means twelve tranches, one renewed each month, so that no result hangs
on the month chosen. "Size" is now market value, capped at 15% a name; two share classes split one company's value. A
company without the figures a rule needs is skipped. Where a paper drops financial companies, or the measure means
nothing for them, so do we; sector labels are today's. All rules are from memory unless marked [read] (search
summaries, 25 Dec 2026); what is ours is said.

| | Strategy | Rule as run |
|---|---|---|
| EY | Basu 1977, low P/E | net income / market value; top fifth; equal weight; a year |
| BM | Fama & French 1993, value | common equity / market value (today's price, not December's); top 30%; size weights; a year |
| AM | Carlisle, *The Acquirer's Multiple* | operating income / enterprise value; 30 best; no financials or utilities; equal weight; a year |
| MF | Greenblatt, *The Little Book That Beats the Market* [read] | rank of operating income / enterprise value + rank of operating income / (net working capital + plant); 30 best; no financials or utilities; equal weight; a year |
| TV | O'Shaughnessy, *What Works on Wall Street*, Trending Value [read] | mean rank on book, earnings, sales, cash flow to price, EBITDA / enterprise value and shareholder yield (a missing one counts as the middle; at least four); cheapest tenth; its 25 best six-month returns; equal weight; a year |
| VM | Asness, Moskowitz & Pedersen 2013 | rank of book-to-market + rank of 12-1 momentum; top third; size weights; monthly. Their weights follow the rank; ours follow size |
| PY | Boudoukh et al. 2007, net payout yield | (dividends + buybacks - shares issued) / market value; top fifth; equal weight; a year. Dividends above 10% of the price are left out as one-offs |
| CP | Blitz & van Vliet 2018, the Conservative Formula [read] | stage 10's CF with its missing leg: calmer half, then the 50 best by rank of 12-1 return + rank of net payout yield; quarterly |
| GP | Novy-Marx 2013, gross profitability [read] | gross profit / assets; top 30%; no financials; size weights; a year |
| GV | the same paper, profitability and value | rank of gross profitability + rank of book-to-market; top 30%; no financials; size weights; a year |
| FS | Piotroski 2000 [read] | the cheapest fifth by book-to-market, F-score 8 or 9; if fewer than ten, the ten best scores; no financials; equal weight; a year. A point whose figures are missing is not given |
| AG | Cooper, Gulen & Schill 2008 | lowest growth of assets; a tenth; no financials; equal weight; a year |
| AC | Sloan 1996, accruals | lowest (net income - operating cash flow) / average assets; a tenth; no financials; equal weight; a year |
| SU | Bernard & Thomas 1989, earnings surprise [read: NBER w20984] | quarter's net income less the same quarter a year before / the spread of the last eight such changes (at least four); top tenth; equal weight; six months. They used analysts or a trend per share; we have total net income |
| SM | Chan, Jegadeesh & Lakonishok 1996 | rank of the surprise + rank of six-month return; top tenth; equal weight; six months |
| QX | S&P 500 Quality index | mean z-score of return on equity, low balance-sheet accruals, low debt / equity; 100 best; size x score; 5% cap; May and November signals. No buffer, no sector cap |
| EX | S&P 500 Enhanced Value index | the same with book, earnings and sales to price |

**Not run:** estimates and revisions (no free dated source), Shiller's CAPE and other market timing (not stock selection),
industry-relative versions, and any mix with the live score. The last waits for a signal that works alone.

### Checks before the results are read

1. All members at market value (ALL) against SPY: monthly correlation at least 0.99, or the market values are wrong
   and nothing is reported.
2. QX against SPHQ (on this index since March 2016) and EX against SPVU (since October 2015): 0.95 from then on, or the row is
   not called the index's.
3. Changing every price and every filing after the signal leaves the targets unchanged (test).

### Judging

Part A, part B, bootstrap, verdict words and the 20 bps run exactly as stage 10, against the same live rules L and the
S&P 500 with dividends, on March 2012 to November 2026 and on 2020 onward. Part B: the 17 and L, alone and in
halves, 18 + 153 = 171 books, chosen on 2012-2019 and judged once from 2020. The reality check covers the 17; the
deflated Sharpe counts 171 + the 221 books of earlier stages.

**Expected, written now:** value (EY, BM, AM, EX, VM) behind the S&P 500, as value was for most of 2012-2020; GP and QX near
it or ahead, because they lean to large profitable technology companies; SU and SM a little ahead of equal weight and
behind the S&P 500; no reality check under 0.10. The most likely false positive is a size-weighted quality book: it
would win by holding the largest companies, not by its rule. ALL is shown beside them for that reason.
Nothing goes live from this stage, and no strategy or rule is added after a result is seen.

### Stage 11 results (25 Dec 2026)

136 runs of the 17 (four start dates, two costs); L and F2 as in stage 10's correction, from March 2012.

**Checks, before any result was read.** (1) ALL against SPY failed at first: correlation 0.984, 1.5 points a year behind.
Chesapeake was 14% of the index: its 200-for-1 consolidation of 2020 is not in the store, because the company has left the
market, and the float rule only looked for values too low. Rule added: for a company without dividend or split
rows, a value above eight times its float is rebuilt too (Chesapeake 200 times, Peabody 14; no such company
is between six and fourteen). All was then rerun. ALL now matches SPY at **0.9995** over 176 months, 13.96% a year against
13.83% (the fund charges 0.09%). (2) QX against SPHQ, 128 months: 0.965, passed, but ours returned 16.6% a year and the fund
13.7%, so QX flatters the real index. EX: Yahoo no longer serves SPVU, so this check **was not made** and EX is not called the
index; against RPV, another S&P value fund, it is 0.968, 11.6% against 11.7%. (3) Scrambled later prices and
filings leave the targets unchanged (`tests/test_research_fundamental.py`).

**2 Mar 2012 to 30 Nov 2026, 10 bps, mean of four start dates** (ALL: every member at market value):

| | A year | Max DD | Sharpe | Names | Turnover | vs L (90% range) | Ahead of L | H1 / H2 | vs S&P 500 | Ahead of it | Against L | Against the S&P 500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2 | 18.30% | -31.5% | 0.86 | 20 | 545% | +4.51 (+2.4 to +7.2) | 100% | +2.0 / +7.1 | +4.31 | 91% | better | better |
| GP | 16.41% | -31.1% | 0.84 | 109 | 17% | +2.61 (-4.0 to +9.2) | 73% | +0.9 / +4.4 | +2.42 | 90% | inconclusive | better |
| AC | 15.76% | -39.6% | 0.74 | 80 | 64% | +1.96 (-4.8 to +9.1) | 68% | -3.3 / +7.5 | +1.77 | 73% | inconclusive | inconclusive |
| QX | 15.39% | -31.2% | 0.83 | 100 | 70% | +1.60 (-4.4 to +6.7) | 67% | -0.2 / +3.4 | +1.40 | 86% | inconclusive | inconclusive |
| GV | 15.35% | -32.6% | 0.83 | 124 | 27% | +1.56 (-4.7 to +6.8) | 65% | +0.2 / +2.9 | +1.36 | 75% | inconclusive | inconclusive |
| AG | 14.67% | -37.8% | 0.74 | 94 | 77% | +0.88 (-6.0 to +7.0) | 55% | -1.6 / +3.3 | +0.69 | 54% | inconclusive | inconclusive |
| PY | 14.52% | -45.4% | 0.72 | 167 | 53% | +0.73 (-6.3 to +7.0) | 53% | -0.5 / +1.9 | +0.53 | 52% | inconclusive | inconclusive |
| ALL | 14.12% | -33.6% | 0.77 | 499 | 12% | +0.32 (-5.5 to +5.5) | 54% | -0.7 / +1.3 | +0.13 | 88% | inconclusive | inconclusive |
| **S&P 500 with dividends** | 13.99% | -33.7% | 0.77 | | | | | | | | | |
| **L, the live rules** | 13.79% | -34.1% | 0.70 | 20 | 475% | | | | -0.19 | 48% | | inconclusive |
| CP | 13.47% | -38.6% | 0.79 | 50 | 158% | -0.33 (-6.2 to +4.0) | 37% | +1.0 / -1.6 | -0.52 | 30% | inconclusive | inconclusive |
| VM | 13.19% | -36.5% | 0.71 | 165 | 222% | -0.61 (-5.2 to +3.9) | 43% | -2.1 / +0.9 | -0.80 | 38% | inconclusive | reject |
| SM | 13.17% | -36.1% | 0.66 | 126 | 164% | -0.62 (-4.7 to +3.8) | 47% | -1.7 / +0.4 | -0.82 | 43% | inconclusive | reject |
| TV | 12.60% | -55.0% | 0.59 | 64 | 66% | -1.20 (-8.8 to +6.2) | 40% | -2.1 / -0.3 | -1.39 | 37% | reject | reject |
| MF | 12.59% | -38.0% | 0.69 | 54 | 52% | -1.20 (-8.1 to +5.1) | 35% | -1.2 / -1.2 | -1.40 | 25% | reject | reject |
| BM | 12.13% | -45.4% | 0.61 | 183 | 18% | -1.66 (-8.1 to +4.5) | 30% | -3.1 / -0.2 | -1.86 | 25% | reject | reject |
| EX | 12.04% | -48.6% | 0.58 | 100 | 42% | -1.76 (-9.1 to +5.3) | 33% | -2.3 / -1.2 | -1.95 | 28% | reject | reject |
| SU | 11.95% | -35.6% | 0.65 | 111 | 156% | -1.84 (-7.5 to +3.1) | 24% | -1.9 / -1.8 | -2.03 | 2% | reject | reject |
| EY | 11.53% | -49.7% | 0.56 | 166 | 52% | -2.27 (-9.8 to +4.5) | 28% | -3.2 / -1.3 | -2.46 | 21% | reject | reject |
| AM | 9.75% | -52.3% | 0.47 | 57 | 58% | -4.05 (-11.3 to +3.2) | 18% | -4.7 / -3.4 | -4.24 | 12% | reject | reject |
| FS | 6.36% | -56.1% | 0.32 | 31 | 84% | -7.44 (-15.5 to -0.1) | 5% | -5.8 / -9.0 | -7.63 | 3% | reject | reject |

**2020 onward:**

| | A year | Max DD | Sharpe | Names | Turnover | vs L (90% range) | Ahead of L | H1 / H2 | vs S&P 500 | Ahead of it | Against L | Against the S&P 500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2 | 21.42% | -31.5% | 0.80 | 20 | 545% | +7.31 (+3.5 to +12.5) | 100% | +6.3 / +8.4 | +7.17 | 88% | better | inconclusive |
| AC | 21.27% | -39.6% | 0.81 | 80 | 64% | +7.16 (-3.7 to +19.3) | 86% | +14.5 / -0.7 | +7.02 | 93% | inconclusive | inconclusive |
| GP | 17.92% | -31.1% | 0.72 | 109 | 17% | +3.81 (-10.6 to +15.6) | 65% | +7.3 / -0.1 | +3.67 | 86% | inconclusive | inconclusive |
| QX | 16.45% | -31.2% | 0.71 | 100 | 70% | +2.34 (-10.2 to +10.5) | 58% | +8.0 / -3.8 | +2.20 | 78% | inconclusive | inconclusive |
| AG | 16.43% | -37.8% | 0.67 | 94 | 77% | +2.33 (-10.0 to +13.4) | 57% | +8.7 / -4.5 | +2.19 | 61% | inconclusive | inconclusive |
| GV | 15.62% | -32.6% | 0.67 | 124 | 27% | +1.52 (-10.5 to +10.6) | 54% | +3.9 / -1.2 | +1.37 | 68% | inconclusive | inconclusive |
| PY | 14.87% | -45.4% | 0.58 | 167 | 53% | +0.77 (-11.4 to +13.1) | 53% | +3.8 / -2.7 | +0.63 | 58% | inconclusive | inconclusive |
| SM | 14.29% | -36.1% | 0.57 | 126 | 164% | +0.19 (-7.6 to +8.2) | 56% | +0.5 / -0.3 | +0.05 | 60% | inconclusive | inconclusive |
| ALL | 14.26% | -33.6% | 0.61 | 499 | 12% | +0.15 (-11.7 to +9.4) | 48% | +3.3 / -3.3 | +0.01 | 48% | inconclusive | inconclusive |
| **S&P 500 with dividends** | 14.25% | -33.7% | 0.62 | | | | | | | | | |
| VM | 14.13% | -36.5% | 0.60 | 165 | 222% | +0.03 (-8.2 to +7.4) | 51% | -1.3 / +1.5 | -0.11 | 56% | inconclusive | inconclusive |
| **L, the live rules** | 14.10% | -33.4% | 0.57 | 20 | 475% | | | | -0.14 | 52% | | inconclusive |
| TV | 12.99% | -53.2% | 0.48 | 64 | 66% | -1.12 (-13.5 to +13.2) | 48% | -1.1 / -1.2 | -1.26 | 52% | reject | inconclusive |
| BM | 12.48% | -45.4% | 0.50 | 183 | 18% | -1.62 (-12.6 to +9.6) | 42% | -2.0 / -1.3 | -1.76 | 44% | reject | inconclusive |
| CP | 11.82% | -38.6% | 0.54 | 50 | 158% | -2.29 (-14.5 to +5.7) | 25% | +0.1 / -5.0 | -2.43 | 21% | inconclusive | reject |
| EY | 11.62% | -49.7% | 0.45 | 166 | 52% | -2.48 (-14.6 to +10.5) | 39% | -2.1 / -3.0 | -2.62 | 40% | reject | inconclusive |
| SU | 11.46% | -35.6% | 0.50 | 111 | 156% | -2.65 (-14.6 to +6.0) | 28% | +1.2 / -6.9 | -2.79 | 5% | inconclusive | reject |
| EX | 11.30% | -48.6% | 0.44 | 100 | 42% | -2.80 (-14.9 to +10.1) | 37% | -3.1 / -2.5 | -2.95 | 38% | reject | inconclusive |
| MF | 11.22% | -38.0% | 0.49 | 54 | 52% | -2.88 (-15.8 to +8.0) | 31% | +0.7 / -6.8 | -3.02 | 26% | inconclusive | reject |
| AM | 10.01% | -49.9% | 0.39 | 57 | 58% | -4.10 (-15.9 to +8.8) | 31% | -2.2 / -6.2 | -4.24 | 32% | reject | reject |
| FS | 3.47% | -54.5% | 0.15 | 31 | 84% | -10.63 (-22.9 to +2.7) | 10% | -9.4 / -12.1 | -10.77 | 12% | reject | reject |

Best of 17 against luck (reality check): GP, p = 0.59 against L and 0.65 against the S&P 500; 2020 onward AC, 0.44 and 0.42.

**Part A.** None of the 17 is better than the live rules by the rule set beforehand. One, GP, passes against the S&P 500
(+2.4 points, both halves, 90% of draws), and the luck check says the best of 17 useless rules would do as well 65% of the time.

- **Value lost.** All of EY, BM, AM, MF, EX and TV returned 1.4 to 4.2 points a year less than the S&P 500, and all but MF
  fell 45-55% against its 34%.
- **Quality was ahead:** GP, GV and QX by 1.4 to 2.4 points at the index's risk, trading 17-70% a year against the live
  book's 475%. But GP held 30% on average in six companies (Amazon, Nvidia, Apple, Meta, Microsoft, Alphabet),
  the index 18%. With the six left out of both (a check, not a strategy), GP leads by 0.9 points, not 2.2.
- **Earnings surprises did not work** in large companies: SU is 2 points behind the S&P 500 and ahead in 2% of draws. Adding six-month
  momentum (SM) is no better than L. Filings come after the announcement, so a test on announcement dates could differ.
- **AC** leads since 2020 (21.3% a year) after trailing before (152nd of 171 books in 2012-2019). Its largest gains
  came from Amazon, Micron and oil producers, whose heavy depreciation reads as low accruals.
- **FS** was the worst. Held for a month instead of a year, the companies scoring 8-9 returned 3.2% a year and the whole
  cheapest fifth 10.7%, so the score itself hurt. Few score that high (one to six in the four months looked at).
- The payout leg helps the Conservative Formula (CP 13.5%, stage 10's CF 12.0% over the same months); it still trails the S&P 500.

**Part B.** 107 of 171 books kept within the drawdown limit. Chosen on 2012-2019: GP + GV, 15.1% a year against L's 13.5%. From 2020:
16.9% against 14.1%, Sharpe 0.71 against 0.57, a smaller fall, ahead at all four start dates and at 20 bps. It **fails** on one count: ahead in
61% of draws, not 90%. 15th of 171 after 2020. Rank correlation of the 171 between the periods: 0.48 on return and 0.55
on Sharpe (0.24 and 0.00 in stage 10): which of these books did better carried over more than among the price-only ones.

**Against what was expected.** Right: value behind, GP and QX ahead, no reality check under 0.10, and the size-weighted quality book
as the likely false positive. Wrong: SU below equal weight, not above; AC and AG ahead of the index.

**Reading.** Nothing here replaces the live book. Gross profitability is the only new lead, and it is weak: large companies
explain more than half of its lead. F2 stays ahead of all 17 (18.3% a year).

**Known weaknesses, left as registered.** Before tax: a book that trades 17% a year would keep more of its gain than one that
trades 475%, and no row shows it. Gross profit is known for 66-74% of non-financial members. Rules mostly from memory. Sector labels are
today's. DuPont to Aug 2017 has no price. S&P 500 only. One sample of 14.7 years, in which a few technology companies led.

## Stage 12: the size-weighted book on the years before it was found (written 25 Dec 2026, before any run)

Owner, 25 Dec 2026: "Let's shift to it if 10 year back test without survivorship biased stocks is showing good track
record", then "Once 10 year is finished, we should test it for 10 more years".

**The last ten years, already in hand (30 Nov 2016 to 30 Nov 2026, 10 bps, four start dates):** F2 19.45% a year, L 13.18%, S&P 500
14.61%; worst falls -26% to -38%. 99.9% of member-months are priced; 2.1% have no volume and get the median size.
Without 2026 (43.8% in F2): 16.9%, 11.4%, 15.2%. Sized by the real market values of stage 11: 17.1%. Without the eight
largest winners' lines (NVDA, TSLA, AAPL, AMZN, META, MSFT, GOOG, GOOGL): 15.6% against L's 11.9%. F2 was chosen on these
years, so they cannot confirm it.

**The test.** The same book on December 1996 to November 2016, of which the part to February 2011 has never been looked at with
F2. Data: github:Johnbrick123/sp500-data, read locally and not committed: every S&P 500 member priced on every day since
1996, the dead ones from CRSP. Script: `scripts/research_long_history.py`. L, F2 and the S&P 500 (SPY with dividends);
four start dates; 10 bps, and 50 bps because trading cost far more before 2001.

**The bias to watch.** The dead companies have prices but no volume: 262 of 500 members in December 1996, 101 in November 2006, 19 in
2010. The engine gives them the median weight, which would shrink the losers in hindsight. So F2 is also run as **F2W**: every such
name gets twice the largest size, i.e. up to the 15% cap. The truth lies between. A name whose sector is unknown is its
own group, so the 40% sector cap does not bind on it.

**Decision, fixed now.** The switch is supported if, on December 1996 to February 2011 at 10 bps: F2 is ahead of L and of the S&P 500 on
average and at three of four start dates at least; F2W is ahead of L; and F2's worst fall is no more than 5
points deeper than L's. Otherwise the live rules stay and the owner decides with the figures. The same data on
2011-2026 must first give F2 within 2 points a year of our own store's 16.95%, or the comparison is not used.

**Expected:** F2 ahead in 1996-1999, badly hurt in 2000-2002, and a deeper fall than the index.

### Stage 12 results (25 Dec 2026)

A year, mean of four start dates, and the mean of their worst falls. Costs 10 bps unless said.

| Period | L (live rules) | F2 | F2W (worst case) | S&P 500 |
|---|---|---|---|---|
| Unseen: Dec 1996 to Feb 2011 | 7.24% (-46.9%) | 8.47% (-50.1%) | 6.37% (-54.3%) | 5.97% (-55.2%) |
| The same at 50 bps | 5.13% | 5.99% | 3.90% | 5.97% |
| Dec 1996 to Nov 2006 | 11.58% | 13.08% | 9.23% | 8.24% |
| **Dec 2006 to Nov 2016 (asked)** | 5.64% | 5.94% | 6.64% | 6.81% |
| Dec 1996 to Nov 2016 | 8.54% | 9.42% | 7.91% | 7.52% |
| The same at 50 bps | 6.45% | 6.98% | 5.47% | 7.52% |
| Dec 2016 to Oct 2026, this data | 13.99% | 19.91% | 19.91% | 15.09% |

| Condition | Result |
|---|---|
| Data agree with our store on 2011-2026 (within 2 points) | Yes: 16.85% against 16.95% |
| F2 ahead of L and of the S&P 500, on average and at 3 of 4 start dates | Yes: 4 of 4 for both |
| F2W ahead of L | **No**: 6.37% against 7.24%, behind at all four start dates |
| F2's worst fall at most 5 points deeper than L's | Yes: 3.2 points |

**Verdict: the switch is not supported; the live rules stay and the owner decides.** F2's lead over L on the unseen years
is 1.2 points a year against almost 6 since December 2016, was seen in 77% of resampled histories, and rests on how the dead companies
are sized. In the ten years before the last ten, F2 trailed the index at two of four start dates and on average.

**How much is missing.** Of the names F2 held in 1996-2006, 34% had no volume (28% of the money); in 2006-2011, 10-11%
(9-10%); since 2011, 1%. F2W puts 81% of the money of 1996-2006 into those names, so it is an extreme and not an
estimate. The data cannot say where between the two the truth lies.

**Checked:** no book held EHC (2003), SIVB or SBNY (2023) when they left the index with their price stopped; their collapse is therefore
not hidden. **Not checked:** volumes or sizes of the dead companies from another source; sectors (31-45% of the
holdings before 2011 have no known sector, so the 40% cap binds less than it would have); tax. F2 resets every month and
turns over about 545% a year, so in a taxable account most gains are taxed each year as short-term ones.

**Expected and wrong:** the worst fall was shallower than the index's, not deeper.

## Stage 13: published momentum strategies since 1972 (written 26 Dec 2026, before any run)

Owner, 26 Dec 2026: with 20 years of data and many papers, we still cannot say which momentum strategies work. The complaint is
fair in one respect: stage 10 ran the published strategies only from 2011, though the longer data were at hand. Fifteen years
cannot tell strategies apart that differ by two or three points a year.

**Data.** github:Johnbrick123/sp500-data (read locally, not committed): 500 members a day since January 1970, 99.998% of
member-days priced, prices from January 1968, dead companies included. Checked before this was written: all members at equal weight against the real
fund RSP since June 2003, daily correlation 0.993 (11.8% a year against 10.8%, ours reset daily and free of fees and costs); against Ken
French's market, monthly correlation 0.96-0.99 in most five-year spans (0.88 in 2000-04, 0.66 since 2025, when the largest companies led). One-day
drops over 35% were read one by one: four are spin-offs or payouts booked as losses [memory] (3Com/Palm, National Service/Acuity, Conexant/Skyworks,
Alberto-Culver/Sally) and get a zero return that day. Smaller ones may remain.

**Books.** 21, first signal December 1971, last day 30 October 2026 (the end of French's file), four start dates, 10 bps
and 50 bps a round trip. From stage 10, as written there: JT, GH, RM, QM, CL, CF, LV, TF, MAD, TSM, DM, FL, JTM, and NM at equal
weight. The dead have no volume and no sector, so JTV, SEC and F2 cannot be run. "The market" in CL and DM is French's. New, from
memory unless said: **J6** 6-month return to a week ago, top tenth, six tranches of six months (Jegadeesh & Titman's main case); **RAM** and
**MSC** the S&P 500 and MSCI momentum indices' rankings, 100 names, equal weight, twice a year; **BSC** JT scaled down to 12% volatility
(volatility of today's picks over 126 sessions: ours), rest in T-bills, after Barroso & Santa-Clara; **FT** JT while the market
is above its 200-day average, else T-bills; **HS** the best average return in the same calendar month of up to ten years before (at least three), Heston &
Sadka; **N20** 12-1 momentum, 20 names. Beside them **L**, the live rules through the engine; **EW**, every member at equal weight,
monthly, with costs; **MKT**, French's market with dividends, no costs.

**Decision, fixed now.** At 10 bps unless said:
- **Works:** against both MKT and EW: ahead in at least 90% of draws and at all four start dates on 1972 to February 2011 (never looked at with
  these strategies), ahead on average since March 2011, and ahead over the whole period at 50 bps.
- **Better than L:** ahead of L on average on both spans; over the whole period ahead in 90% of draws, at all four start dates and at 50 bps, and a worst fall no
  more than 5 points deeper.
- Proposed to the owner as the live book only if both. The best of 21 is held against luck (reality check).
- **Would picking have helped?** The best three of 1972-1998, by return and by Sharpe, are followed through 1999-2026; the rank correlation of the 21 is reported.

**Expected:** the 12-1 family well ahead of the market to 2000 and little ahead since; CF and LV with the best Sharpe; TF and JTM last after costs; L among the
better ones. No strategy or rule is added after a result is seen.

### Stage 13 results (26 Dec 2026)

A year, mean of four start dates, 10 bps unless said. The last day is 30 September 2026, not 30 October as planned: the
engine's run of L closes its last month there. "Fall" is the mean of the worst falls over the whole period.

| | 1972-2026 | Fall | 1972 to Feb 2011 | Since Mar 2011 | 1972-1998 | 1999-2026 | Since Nov 2006 | Whole, 50 bps | Names | Turnover |
|---|---|---|---|---|---|---|---|---|---|---|
| FL | 17.5% | -75% | 14.8% | 24.6% | 21.6% | 13.6% | 15.9% | 16.6% | 8 | 188% |
| N20 | 16.4% | -66% | 16.7% | 15.6% | 22.4% | 10.9% | 10.0% | 14.4% | 20 | 440% |
| NM | 15.7% | -56% | 17.0% | 12.4% | 21.4% | 10.4% | 10.1% | 13.8% | 100 | 424% |
| HS | 15.3% | -63% | 17.2% | 10.6% | 20.5% | 10.4% | 9.9% | 10.7% | | |
| QM | 15.1% | -63% | 16.2% | 12.3% | 21.9% | 8.8% | 7.7% | 14.0% | | |
| JT | 15.0% | -59% | 15.5% | 13.8% | 20.2% | 10.2% | 9.4% | 13.3% | 50 | 386% |
| **J6** | 14.9% | -56% | 14.8% | 15.1% | 17.4% | 12.5% | 11.6% | 14.1% | 131 | 172% |
| RAM | 14.5% | -52% | 14.9% | 13.4% | 19.1% | 10.2% | 10.3% | 13.9% | 100 | 121% |
| RM | 13.9% | -57% | 14.0% | 13.8% | 17.9% | 10.1% | 11.1% | 12.2% | | |
| CF | 13.6% | -45% | 14.5% | 11.6% | 18.1% | 9.4% | 9.2% | 12.8% | 50 | 190% |
| MAD | 13.5% | -55% | 13.8% | 12.9% | 15.9% | 11.3% | 10.4% | 11.6% | | |
| DM | 13.2% | -45% | 14.5% | 10.0% | 16.1% | 10.4% | 9.2% | 11.8% | | |
| FT | 13.0% | -44% | 14.3% | 9.6% | 15.8% | 10.2% | 9.2% | 11.5% | | |
| TF | 12.9% | -61% | 14.4% | 9.1% | 18.4% | 7.7% | 7.9% | 9.4% | | |
| TSM | 12.8% | -52% | 13.2% | 11.6% | 17.0% | 8.7% | 8.4% | 11.7% | | |
| EW, all members | 12.4% | -60% | 12.6% | 11.8% | 14.8% | 10.0% | 10.1% | 12.2% | | |
| JTM | 12.3% | -51% | 13.8% | 8.5% | 19.2% | 5.8% | 5.2% | 9.5% | | |
| GH | 12.1% | -48% | 12.3% | 11.6% | 14.9% | 9.5% | 9.3% | 11.6% | | |
| **L, the live rules** | 11.9% | -47% | 11.3% | 13.4% | 13.9% | 10.0% | 9.9% | 9.8% | 20 | |
| LV | 11.7% | -40% | 12.2% | 10.4% | 14.7% | 8.8% | 8.8% | 11.4% | | |
| BSC | 11.5% | -30% | 12.8% | 8.3% | 16.5% | 6.8% | 6.3% | 10.3% | | |
| MKT, no costs | 11.2% | -55% | 10.2% | 13.8% | 13.4% | 9.1% | 11.2% | 11.2% | | |
| MSC | 11.1% | -51% | 11.5% | 10.1% | 15.0% | 7.4% | 7.5% | 10.6% | | |
| CL | 10.7% | -42% | 11.8% | 8.1% | 12.0% | 9.6% | 8.7% | 8.8% | | |

**By the rule: none "works", none is "better than L" in full.** What each of the nearest lacks:
- **J6:** ahead of the market and of EW on every span above and at every start date, but against EW on the unseen span in 89% of draws,
  not 90%. Ahead of L on every span, at all start dates, at 50 bps and in 99% of draws; its fall is 9 points deeper than L's.
- **N20, FL:** the same condition against EW (89%, 73%), and falls 20 and 28 points deeper than L's.
- **NM, QM, RAM:** pass everything before 2011 and trail the market since.

**Reading.**
1. **Momentum was real.** The best of 21 against the market is luck with p = 0.02. In 1972-1998 every plain 12-1 book beat the market by
   5 to 9 points a year.
2. **Most of it has gone since.** In 1999-2026 the same books lead by about 1 to 2 points before higher costs. Without 2026, J6 since
   March 2011 returns 13.3% against the market's 13.7%.
3. **The plain rule with the longest hold lasted best.** J6 (six-month winners, each held six months) led the market in 75% of all
   ten-year windows, and L in every one of them. With RAM it also trades least.
4. **The extras did not help.** Volatility scaling, trend filters, minimum variance and the trend factor all lowered returns after 1998, although they cut the
   falls (BSC -30%, FT -44%).
5. **The live rules are weak on 55 years:** 0.7 points over the market, behind it at 50 bps and since November 2006, and behind the
   plain 20-stock 12-1 book (N20) on the whole period. L falls less. Which of its filters costs the return has not been tested.
6. **Picking the past winner did little.** The best three of 1972-1998 by return were N20, QM and FL; later 10.9%, 8.8% and 13.6% against
   9.1%. Rank correlation between the halves: 0.26 on return, -0.47 on Sharpe.

**Checked:** against Ken French's top momentum tenth (all US stocks, by value), monthly correlation JT 0.94, J6 0.91, N20 0.92; JT 20.3% a year
against 20.8% in 1972-1998 and 10.7% against 12.5% since. **Not checked:** past trading costs, which were often above 50 bps before the 1990s;
tax; the new rules' texts, which are from memory; smaller spin-offs booked as losses. The span since 2011 had been looked at before for most of these books.

**Expected and wrong:** L was not among the better ones; CF and LV had good but not the best Sharpe (NM did).

## Stage 14: which part of the live rules costs return (written 26 Dec 2026, before any run)

Owner, 26 Dec 2026: "Yes" to testing the live rules' filters one by one on the 55 years. Stage 13 showed L behind the plain 20-stock
12-1 book on the whole period (11.9% against 16.4% a year). Script: `scripts/research_live_parts.py`; data, dates, start days and
costs as stage 13, through the engine itself.

**Twelve changes, one at a time:** no 50-day average filter (noEMA); no 52-week-high filter (noHigh); neither (noFilt); no
buffer (buf20); a buffer of 80 (buf80); no sector limit (noSec; before 2011 a third or more of the names have no known sector, so this says little);
ranking on return instead of return over volatility (ret); back to 5% every month (mon); 50 stocks at 2% (n50); the one-month window dropped from
the score (no1m); six months only (w6); twelve months only (w12).

**Rule, fixed now.**
- *First half, 1972-1998:* a change passes if it is ahead of L in 90% of draws, at all four start days, and at 50 bps.
- The changes that pass are put together in one book, once. Of changes to the same setting only the one with the highest return is kept
  (noFilt over its two halves if it passes; one of buf20, buf80 and n50; one of no1m, w6 and w12).
- *Second half, 1999-2026:* that book is proposed to the owner if it is ahead of L in 90% of draws, at all four start days, at 50 bps, and
  its worst fall is no more than 5 points deeper. It is judged once. If nothing passes the first half, nothing is proposed.
- A change that looks good only in the second half is reported and not proposed.

The 50 bps figures come from the 10 bps run and its turnover; the report checks that against L's real run at 50.

**Not clean:** the second half contains 2011-2026, on which some of these changes were tried before (stages 1-9).
**Expected:** the two filters cost most, by selling winners in short dips; ranking on return adds return and deepens the fall.

### Stage 14 results (26 Dec 2026)

Mean of four start days, 10 bps unless said, points a year against L; "draws" is the share of resampled histories ahead of L.

| Change | 1972-1998: a year | against L (draws, starts) | 1999-2026: a year | against L (draws, starts) | Worst fall | Turnover | Passes the first half |
|---|---|---|---|---|---|---|---|
| **L, the live rules** | 13.9% | | 10.0% | | -47% | 480% | |
| w12, twelve months only | 18.0% | +4.2 (100%, 4) | 8.7% | -1.3 (18%, 0) | -50% | 400% | yes |
| ret, plain return | 17.3% | +3.5 (98%, 4) | 11.6% | +1.7 (82%, 4) | -53% | 433% | yes |
| noFilt, neither filter | 15.0% | +1.1 (100%, 4) | 10.5% | +0.5 (85%, 3) | -48% | 443% | yes |
| noEMA, no 50-day filter | 14.9% | +1.1 (100%, 4) | 10.3% | +0.3 (86%, 3) | -47% | 444% | yes |
| buf80, buffer of 80 | 14.8% | +0.9 (99%, 4) | 10.1% | +0.1 (63%, 2) | -48% | 373% | yes |
| no1m, no one-month window | 14.5% | +0.6 (98%, 4) | 9.9% | 0.0 (53%, 2) | -48% | 443% | yes |
| noSec, no sector limit | 13.8% | -0.1 (15%, 1) | 9.8% | -0.2 (21%, 2) | -47% | 480% | no |
| noHigh, no 52-week-high filter | 13.8% | -0.1 (22%, 2) | 10.1% | +0.2 (67%, 2) | -49% | 483% | no |
| mon, monthly reset | 13.6% | -0.3 (5%, 0) | 10.0% | 0.0 (56%, 3) | -47% | 508% | no |
| n50, 50 stocks | 13.6% | -0.3 (39%, 1) | 9.0% | -1.0 (19%, 0) | -44% | 388% | no |
| buf20, no buffer | 13.0% | -0.9 (2%, 0) | 9.5% | -0.5 (15%, 1) | -47% | 652% | no |
| w6, six months only | 12.6% | -1.3 (6%, 0) | 11.1% | +1.1 (95%, 3) | -47% | 474% | no |
| **Combined by the rule:** noFilt + buf80 + ret + w12 | 22.2% | +8.3 (100%, 4) | 10.4% | +0.5 (54%, 3) | -62% | 154% | |

**Verdict: nothing is proposed; the live rules stay.** The combined book fails the second half on draws (54%, 90% needed), start days (3 of 4)
and depth (its worst fall is 16 points deeper). It passes at 50 bps (9.7% against 7.9%), because it trades a third as much.

**Reading.**
1. **No single filter explains the lag.** Dividing return by volatility costs most: plain return led in both halves at every start day, and also fell
   6 points deeper. By the rule it could only be proposed as part of the combined book.
2. The 50-day filter cost about a point a year before 1999 and 0.3 since. It did not make the worst fall shallower. The 52-week-high filter did next to nothing.
3. **The best look-back changed sides:** twelve months led before 1999 and trailed after, six months the reverse. The mix of windows in the live
   score is a fair hedge.
4. The buffer earns its place, and more of it did no harm. Twice-yearly resets cost nothing.
5. A gain of 8 points in the first half became half a point in the second. That is what choosing by past return is worth here.

**Checked:** L rerun here equals stage 13's to four decimals; 50 bps from turnover is within 0.01 point of the real 50 bps runs. **Not checked:** tax, interactions
between changes other than the one combined book; the sector limit before 2011 (sectors unknown for a third or more).
**Expected:** right on plain return; wrong on the filters, which cost less than thought.
