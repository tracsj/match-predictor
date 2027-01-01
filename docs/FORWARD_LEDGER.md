# Forward ledger

Predictions committed before kickoff, graded as results landed. Rewritten from
`predictions/*.csv` on every run, so nothing here is accumulated by hand.

**Read the CLV column first.** Distinguishing a 2% edge from zero needs roughly
43,632 bets at average odds 3.2; CLV converges about a hundred times
faster and is what correctly said stop in the backtest.

**The benchmark changed, and it is not softer.** The settled study graded against
Pinnacle closing, which left the feed in 2026/27. The Betfair Exchange close
replaces it, and on the 16,875 matches carrying both it is an equally accurate
estimate of the truth — de-vigged RPS 0.20404 against Pinnacle's 0.20408 — on a
quarter of the margin, 1.0089 against 1.0389. Its prices run 3.9% longer, so
beating it is if anything harder. CLV below is a like-for-like exchange ratio.

**Exchange ROI below is pre-commission.** 2–5% of net winnings is not deducted,
and that would absorb most of the price advantage. CLV is immune to it, since
both legs are exchange prices and the commission cancels in the ratio.

## Provenance

Each file's commit time against the earliest kickoff it predicts. A file
committed at or after any of its own kickoffs is not graded at all.

**The newest file normally shows `uncommitted` here, and that is correct.**
Grading runs before the commit step, so the file this run just wrote is still
untracked while this table is being built. It is committed moments later, in
the same workflow step that commits this ledger, and grades normally from the
next run onward. Nothing needs fixing.

```
                file  rows        committed_at       first_kickoff      status
      2026-08-18.csv     3 2026-08-18 15:09:29 2026-08-19 20:00:00          ok
      2026-08-21.csv   165 2026-08-21 18:56:49 2026-08-21 19:00:00          ok
      2026-08-25.csv     5 2026-08-25 15:15:44 2026-08-25 20:00:00          ok
      2026-08-29.csv   164 2026-08-29 02:12:11 2026-08-29 12:00:00          ok
      2026-09-01.csv    48 2026-09-01 18:33:38 2026-09-01 19:45:00          ok
      2026-09-04.csv   178 2026-09-04 20:52:58 2026-09-05 12:00:00          ok
      2026-09-11.csv   169 2026-09-11 20:57:57 2026-09-12 12:00:00          ok
      2026-09-15.csv    29 2026-09-15 18:54:32 2026-09-15 19:00:00          ok
      2026-09-18.csv   177 2026-09-18 20:52:36 2026-09-19 12:00:00          ok
      2026-09-25.csv    36 2026-09-25 21:42:08 2026-09-26 13:00:00          ok
2026-09-29T2040Z.csv     2 2026-09-29 21:48:03 2026-09-30 19:45:00          ok
2026-10-02T2047Z.csv    45 2026-10-02 21:55:04 2026-10-03 12:30:00          ok
2026-10-09T2056Z.csv   181 2026-10-09 22:03:14 2026-10-10 11:30:00          ok
2026-10-13T1957Z.csv     5 2026-10-13 21:05:03 2026-10-14 19:45:00          ok
2026-10-16T1936Z.csv   151 2026-10-16 20:41:47 2026-10-17 11:30:00          ok
2026-10-20T1800Z.csv    27 2026-10-20 19:05:25 2026-10-20 19:45:00          ok
2026-10-23T2001Z.csv   174 2026-10-23 21:10:34 2026-10-24 11:30:00          ok
2026-10-27T1845Z.csv    38 2026-10-27 18:52:59 2026-10-27 19:45:00          ok
2026-10-30T2047Z.csv   177 2026-10-30 20:53:44 2026-10-31 10:30:00          ok
2026-11-03T2007Z.csv     5 2026-11-03 20:12:07 2026-11-04 19:30:00          ok
2026-11-06T2133Z.csv   140 2026-11-06 21:40:15 2026-11-07 10:30:00          ok
2026-11-13T2201Z.csv    50 2026-11-13 22:07:40 2026-11-14 12:30:00          ok
2026-11-20T2244Z.csv   174 2026-11-20 22:53:14 2026-11-21 10:30:00          ok
2026-11-24T2303Z.csv    12 2026-11-24 23:07:29 2026-11-25 18:00:00          ok
2026-11-28T0005Z.csv   159 2026-11-28 00:12:08 2026-11-28 12:00:00          ok
2026-12-02T1150Z.csv    17 2026-12-02 11:57:42 2026-12-02 18:00:00          ok
2026-12-04T2316Z.csv   144 2026-12-04 23:24:02 2026-12-05 10:30:00          ok
2026-12-09T0006Z.csv    17 2026-12-09 00:12:32 2026-12-09 18:00:00          ok
2026-12-12T1804Z.csv    77 2026-12-12 18:10:01 2026-12-12 18:30:00          ok
2026-12-16T0634Z.csv     2 2026-12-16 06:41:08 2026-12-16 17:00:00          ok
2026-12-18T2032Z.csv   164 2026-12-18 20:37:43 2026-12-19 10:30:00          ok
2026-12-22T1957Z.csv     8 2026-12-22 20:02:55 2026-12-22 20:45:00          ok
2026-12-25T2122Z.csv    96 2026-12-25 21:28:26 2026-12-26 12:30:00          ok
2026-12-29T2049Z.csv    14 2026-12-29 20:55:46 2026-12-30 19:30:00          ok
2027-01-01T2218Z.csv   100                 NaT 2027-01-02 11:30:00 uncommitted
```

## Coverage

- Predictions committed: **2,853**
- Results landed: **2,832**
- Awaiting result: **21**
- Divisions: **22**, kickoffs 2026-08-19 20:00:00 → 2026-12-30 20:15:00

## Schedule coverage

Every corpus fixture in the divisions and date span we have predicted, by
kickoff slot, and whether a prediction exists for it. **A miss here is not a
bad prediction — it is no prediction at all**, which is the failure mode that
does not announce itself.

- Fixtures in scope: **3,414** across 22 divisions
- Predicted: **2,832**
- Missed: **582**

Worst slots first. `scripts/forward_coverage_attribution.py` says why each was missed.

```
weekday  hour  fixtures  predicted  missed
    Fri    19       191         10     181
    Tue    19       235         87     148
    Sat    15       934        883      51
    Fri    20        49          3      46
    Fri    17        37          0      37
    Mon    15        24          4      20
    Tue    20        22          6      16
    Fri    18        12          0      12
    Sat    12       197        187      10
    Sat    14       133        125       8
    Sat    17       159        151       8
    Tue    18         7          0       7
```

## Forecast quality

```
                          model    n    rps  log_loss  brier    ece  accuracy
              the net (forward) 2832 0.2061    0.9939 0.5927 0.0189    0.5148
market, exchange close (n=2832) 2832 0.1999    0.9738 0.5791 0.0142    0.5272
           the net, same subset 2832 0.2061    0.9939 0.5927 0.0189    0.5148
```

The market band to sanity-check against is RPS 0.19–0.21. Outside it, suspect
the pipeline before the model.

## Closing-line value

Bet at the pre-close exchange price recorded at prediction time; grade against
the exchange close of the same selection.

**Read `pct_shortened` against `null_rate`, never against 50%.** The overround
tightens toward kickoff, so prices lengthen by default and a selection picked at
random inside the rule's odds band shortens less than half the time. `null_rate`
is that rate, measured on these same settled rows over every cell the rule could
legally have bet. Testing against 0.5 instead is what put a withdrawn reading
into `docs/PHASE6_RESULT.md`.

The null is measured here rather than imported. Pinnacle's pre-close was a
mature price; this one is a Tuesday/Friday snapshot taken a day out, and the
overround line below is what makes the difference legible rather than surprising.

```
    taken_at  n_bets  n_days  mean_ratio  pct_shortened  null_rate  excess_pp  two_prop_p  day_clustered_p
exchange_pre    1455      75      0.9846         0.4034     0.3489     5.4579      0.0001           0.0000
```

**The mechanism, on these rows.** The pre-close book sums to
1.0490 and the close to 1.0098, tightening in 90% of 2810 rows.
That is where the default lengthening comes from, and it is measured rather
than assumed.

**Treat this as an early number, not a finding.** The null is itself an
estimate, from **6957** eligible cells, and a binomial against
it would treat it as exact. `two_prop_p` does not, and accounts for that.

**`day_clustered_p` is the one to read, and it needs matchdays to read.**
Bets sharing a matchday share news and market-wide moves, so they are not
independent draws — block-bootstrapping days is what `bootstrap_ci` has
always done for ROI and what the shortening test did not do until
2026-08-27. On the two settled results that correction decided both:
Phase 6 fell from p 0.018 to 0.154, and H1's out-of-sample lower stratum
from 0.011 to 0.118. It is blank above until the forward record spans 20
matchdays, because a bootstrap over a handful of days estimates the error
downward and returns a p smaller than the uncorrected one — the correction
appearing to strengthen the result is the correction failing.

The graded bets are also a subset of the null's cells, which dilutes the
null toward the model and makes the comparison conservative. Nothing here
clears the p < 0.01 this project requires before claiming an edge.

## ROI, led by the sharpest price

```
       price_set  n_eligible  n_bets     roi  roi_lo  roi_hi  hit_rate  avg_odds                                  note
  exchange_close        2832    1717 -0.0034 -0.0631  0.0668    0.3128    3.4377  the sharpest price still in the feed
      b365_close        2832    1118 -0.1120 -0.1812 -0.0173    0.2809    3.4196 a book you could hold an account with
market_max_close        2832    1467 -0.0669 -0.1544  0.0108    0.2979    3.4282                      optimistic bound
market_avg_close        2832    1051 -0.1629 -0.2456 -0.0647    0.2731    3.3681        softer benchmark, for coverage
```

Rule: pre-registered: ev>=0.05, odds 1.5-5.0: bet the max-EV outcome when EV >= +0.050 and price in [1.5, 5.0] — fixed by `docs/PREREGISTRATION.md`.

A result positive only in the market-maximum column is price shopping rather
than forecasting, and is the strategy that got Kaunitz et al. stake-limited
into uselessness.

