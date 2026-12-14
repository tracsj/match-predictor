# The programme — hypothesis registry

**Live working doc.** Updated whenever a hypothesis changes status, and reconciled at every session wrap-up.

---

## Where we are — read this first

**2026-12-12: the refresh no longer fails a run on one timeout.** The Friday 12-11 forward run, which GitHub started at 08:10 UTC on Saturday (about 15 hours after its 17:07 slot), failed when one 60-second read timeout on `extra/CHN` stopped the refresh. It was re-run at 17:59 and passed, and flagged 106 fixtures (Fri 17:00 to Sat 18:00 UTC) that no run predicted before kickoff. The Friday-evening part of that was lost to lateness; only Saturday's daytime fixtures were lost to the timeout. Fixed in `b7d2b75`: `refresh_current()` now force-fetches through `download_all(force=...)` instead of deleting first, every fetch retries twice (5s, 20s), and an extra country that still fails keeps its previous copy and becomes a run-page warning (`stale`). A main division is still fatal, by choice: predicting on a corpus missing its last round changes what the record means. Pinned by `tests/test_refresh_fetch.py`; a dispatched run on the new code (49010033676) refreshed with errors=0 stale=0. **Count holds at 49; 360 tests green.**

- **Next concrete action, unchanged:** the Friday lateness fallback below, a local `launchd` job running `gh workflow run forecast.yml` on Friday afternoons. Stephen was asked again on 12-12 and said not now; this weekend's 15-hour start is fresh evidence for it when it next comes up.
- **Check on Tuesday 12-15:** the 13:07 UTC run is the first scheduled use of the new refresh. Its log line should read `refresh ... errors=0 stale=N`; a `stale` above zero is the tolerance working, and the `::warning::` names the country.

**Read on 2026-11-28 to 11-30: prediction markets (Kalshi, Polymarket), and set down.** Stephen asked whether the hunt should widen to prediction-market arbitrage. A literature sweep, compiled by Claude Duet on 2026-11-28, is in Stephen's Drive under the title "Prediction market edge: literature sweep". Its answer is that no published evidence shows a large, repeatable edge at solo scale, and Stephen's ruling on reading it was that there is not enough edge to pursue. **Nothing was fitted, priced or backtested, so the count holds at 49** and none of this is a hypothesis file. The three ideas the sweep proposed, and why each was left:

| idea | why it was left |
|---|---|
| Kalshi sports moneylines lag Pinnacle | the gap is about 1 point against a taker fee of up to 1.75c plus spread; the same shape as H3. A public dataset exists for a backtest (`SmartStake/mlb-mainlines` on Hugging Face) |
| Maker orders on the overpriced side of Kalshi markets | the one measured after-fee positive (+1.9%, sd about 33%, Bürgi et al.); its authors doubt it scales, and a paper test has to simulate fills |
| Kalshi daily-high temperature favourites in the final hours | measured on Polymarket only, on one small sample, at trade sizes of $6 to $37 |

**Re-check before quoting any of it.** Three of the sweep's sources were spot-checked by fetching them on 2026-11-30: the SmartStake page (its four figures confirmed; the 6.5-minute lag rests on 131 moves and ignores fees), arXiv 2610.13593 and arXiv 2607.14430 (both exist and match in their abstracts; the sweep's finer figures are not in the abstracts and were not verified). The other sources, the fee schedules and the New York legal timeline were not checked. The next concrete action below is unchanged.

**Status check: 2026-11-27, wrapped 11-30.** A read-only session: Stephen asked whether the model ever beats the odds. Nothing was fitted, no script or control was run, and no code changed; the session read `docs/FORWARD_LEDGER.md` from `origin/master` and grepped `src/eval/betting.py`. **Count holds at 49; 352 tests green.**

**The 09-29 "check first" is answered: the retry slots did not fix Friday evenings.** Read from the ledger on `origin/master` at `f506eec` (run of 2026-11-28T00:12Z); re-read it before quoting.

- Fri 19:00 stands at 10 predicted of 151, and Fri 20:00 at 3 of 38. Between the 11-03 ledger and this one Fri 19:00 gained 26 fixtures and no predictions.
- The Friday runs since then committed at 21:40, 22:07 and 22:53 UTC, and the 11-27 run at 00:12 UTC on Saturday, against cron slots of 16:07–17:37 UTC in `.github/workflows/forecast.yml`. GitHub's delay is outrunning the slots.
- **Next concrete action:** the fallback Stephen deferred on 09-29, a local `launchd` job that runs `gh workflow run forecast.yml` on Friday afternoons. It has not been put to him again; ask before building it.

**One ledger defect, found and not fixed.** `src/grade.py` (lines 473 and 479) still writes "It is blank above until the forward record spans 20 matchdays" and "Nothing here clears the p < 0.01 this project requires" under a CLV row that is neither blank nor short of the bar: 1,110 bets over 54 matchdays, 39.10% shortened against a 34.31% null, `two_prop_p` 0.0024, `day_clustered_p` 0.0002. Make both sentences conditional on the row. The ledger itself is machine-written, so the fix goes in `src/grade.py` only.

**What the forward record says, at 2,135 settled matches.** The net's RPS is 0.2069 against the exchange close at 0.2004. The pre-registered rule returns +1.1% at the exchange close before commission, with an interval of −6.0% to +8.9%. The shortening excess above is the forward view of what H1 and H3 found, on the same market and model, so it is converging and not a new result.

**Local `master` has diverged from `origin/master`**: two local housekeeping commits (`3258f2a`, `467ff28`) plus this wrap-up are unpushed, and the forward runs since 11-03 are unpulled. Rebase onto `origin/master` before the next push; the forward runs touch only `predictions/` and the ledger.

**Last operational session: 2026-09-29.** The Tuesday forward run failed, and the cause was upstream. **GitHub had started every scheduled run 2h22m–7h43m late**, and on 09-29 the Championship-night fixtures kicked off during training. The guard refused the file correctly, but it also threw away the 2 fixtures still to come. `scripts/forward_coverage_attribution.py` then accounted for the 134 fixtures no run had ever predicted:

- **87 were lost to lateness**: all 86 Friday 19:00/20:00 misses, plus one on a Tuesday.
- 21 were lost to the 09-08 HTTP 503 outage.
- 11 the feed could not reach: 10 Friday 17:30/18:00 kickoffs and one Tuesday 13:00.
- 15 were absent from their run's file.

The facts are in `docs/research/00-measured-facts.md`. Fixed and pushed (`7b1ebc1`, `78cdc35`):

- A run drops late fixtures instead of refusing the file, and warns on the Actions page when fixtures were never predicted.
- There is one file per run (`predictions/<UTC>.csv`).
- There are four cron slots each on Tuesday and Friday.
- Checkout fetches the branch tip, so a queued run sees the earlier run's file.

A manual dispatch then predicted the 2 rescued fixtures and committed them before kickoff. **Count holds at 49; 352 tests green.**

**Check first next session: did the retry slots work?** Run `gh run list --workflow forecast.yml -L 12`:

- Tuesday 2026-10-06 and Friday 10-09 should each show several `schedule` rows.
- Later runs should print `skipping N fixtures already predicted` rather than re-predicting, and none should show a rejected push.
- Then read the ledger's Schedule coverage table for Fri 19/20. If Friday evenings are still missed, GitHub's delay is outrunning the slots, and the fallback is a local `launchd` job that triggers the workflow manually (`gh workflow run forecast.yml`). Stephen chose slots first on 2026-09-29.

**Two small forward-ledger defects, found and not fixed:**

- 3 rows in `predictions/2026-08-18.csv` carry old team keys (`atl madrid`, `bradford city`, `rayo vallecano`), so they never join a result.
- `F1|20260823|paris sg|rennes` was predicted with home and away swapped relative to the result.

The committed files must not be edited. The candidate fix is for `src/grade.py` to re-derive the key from `home_raw`/`away_raw` at grade time. Whether that is honest for the swapped fixture is an open question: the prediction was for the other venue.

**After that, the next concrete action is unchanged:** the n-outcome harness generalisation (item 4 below).

**Session 2026-08-27 (second session that day).** Three things were fixed that nobody had listed as broken, and programme item 2 was closed. **Count holds at 49; 348 tests green.**

**The next concrete action: the n-outcome harness generalisation** — roughly 23 lines across `src/eval/metrics.py`, `src/models/net.py`, `src/models/baselines.py` and `src/eval/betting.py`, moving sport-specific code under `src/sports/football/`. `devig.py` and `split.py` already generalise. It is item 4 below and it is now the *only* thing standing in front of both remaining hypotheses, which makes the H2-vs-H4 ordering question moot until it is done. Do it as its own change with its own tests: a two-outcome bug looks exactly like a two-outcome edge.

**Carry one small item into that change.** `two_proportion_p` currently lives in `src/grade.py`, which has grown from a grading module into one that also holds statistics. It is a general statistic with one caller; `src/eval/` is where it belongs. The generalisation touches `betting.py` anyway, so that is the cheap moment to move it. `grade.py` is 537 lines and `betting.py` 545 — both grew this session, and `betting.py` is still cohesive while `grade.py` is the one drifting.

~~**⚠️ The forward workflow's cron has never fired on this repository.**~~ *Answered: it has fired on every Tuesday and Friday since 08-28. It fires hours late, which is the 2026-09-29 session's subject.* Three manual dispatches succeeded on 2026-08-27 and the workflow is registered and `active` with both cron lines on `master`, but every run so far is a `workflow_dispatch`. **The first scheduled fire is Friday 2026-08-28 at 17:15 UTC.** Confirm it landed: `gh run list --workflow=forecast.yml --limit 3` should show a row with event `schedule`. If it did not, the cause is not the file — check that the repository has not been marked inactive and that `master` is still the default branch.

**Session 2026-08-27.** The forward workflow was rescued from a publishing accident, and the CLV null correction finally reached the code. **Count unchanged at 49** — nothing here fitted a model or searched for edge.

**The correction that had never been enacted.** The 2026-08-17 session established that testing CLV against a 50% shortening rate is wrong and wrote it into `CLAUDE.md`, `docs/` and three pre-registrations. `clv_report` went on hardcoding `binomtest(..., 0.5)` and `ttest_1samp(ratio, 1.0)` for ten days, so **every forward ledger this project has written tested the model against a coin flip.** Both nulls are now required keyword arguments with no default; every settled caller passes `0.5`/`1.0` explicitly and reproduces its recorded numbers unchanged (`h1_holdout_tiers.py` still prints lower 309 bets, 0.3819, +0.0674, z 2.55, p 0.0108). The ledger also stopped reprinting the withdrawn "wrong side of the market's own movement" gloss, which `src/grade.py` had been emitting on every run.

**And the exchange ladder's null is nothing like Pinnacle's — 31.8% against 45–48%.** Measured on 415 band-eligible cells from the settled forward rows, with the mechanism measured beside it: the exchange pre-close book sums to **1.0603** against a close of **1.0213**, tightening in **88% of 167 rows**, because `bfe*` arrives through `fixtures.csv` at a median **21 hours** before kickoff rather than as a mature price. Odds-matching moves it by 0.0012 (`scripts/forward_matched_null.py`), so the gap is not a mix artifact. **Borrowing Pinnacle's number here would misstate the null by 13 points** — larger than any margin this project has claimed.

**What that does to the forward CLV, stated as the early number it is.** Against 0.5 the ledger reported 0.4405 shortened at p = 0.44, which reads as nothing. Against the measured 0.3181 it is **+12.24pp**, two-proportion p **0.031** (binomial 0.019, which treats the null as exact). On **84 bets**, with days unclustered, and the graded bets sitting inside the null's own cells. **It clears nothing** — the project's bar is p < 0.01 — and the ledger says so in its own words. Watch it; do not build on it.

**Last session: 2026-08-17 (third session that day).** Three hypotheses' worth of work landed: **H1 settled (supported, then heavily qualified), Phase 6's CLV reading withdrawn, and H3 settled (supported, and useless).** The count moved 47 → 49. **337 tests** green at close.

**The through-line, and it is one finding wearing three hats.** Every CLV number this project had ever reported was tested against a null of 1.0 / 50% — the assumption that the pre-close and the close are on average the same price. **They are not.** Pinnacle's overround tightens toward kickoff every season, so prices lengthen by default and a randomly chosen band-eligible selection shortens only 45–48% of the time. Correcting that null changed the reading of everything it touched.

**H1 — settled, supported, and not the finding it claimed.** Its pre-registered test passed (lower stratum CLV 1.0083, 52.53% shortened, 9,920 bets, p < 0.0001), recorded *before* any control ran. The controls then corrected three of its readings. Against each tier's own drift, **tier 1 is the only tier indistinguishable from its own baseline** (+0.70pp, z = 1.35); tiers 2–5 run +4.16, +7.68, +8.65, +4.25pp. So the model anticipates line movement everywhere except the top flight, most strongly in tiers 3–4, and the gradient is not monotone. Out of sample on 2025-26: lower +6.74pp (z 2.55) against +7.09pp in sample — directionally consistent, **not** a replication, and inconclusive by the 3,250-bet floor. `docs/H1_RESULT.md`.

**Phase 6 — its CLV reading is withdrawn.** Pre-registered at `docs/PREREG_PHASE6_NULL.md`, gated on reproducing the published row (it did, to four decimals). Observed 0.4241 shortened against an odds-matched null of 0.3926 — **above the interval, +3.15pp at p = 0.018**. Narrow, and short of the p < 0.01 bar. Superseded passages are marked in place rather than rewritten. **Its ROI tables and "the rule lost money" conclusion are untouched.**

**H3 — supported, and useless, which is the most useful thing here.** Movement direction is forecastable: +4.27pp over a matched null, z 6.96, p 3e-12, accuracy 44.39% against a 39.89% baseline. But the gain is **−0.15% of price against a 5.08% margin**, so it is a forecasting result and not a strategy. And on 6,173 shared rows it did **not** beat the match model's incidental signal (+3.98pp vs +4.50pp, p 0.65). **The market moves toward what a decent match model already thinks, with no separable microstructure signal on top.** `docs/H3_RESULT.md`.

**What that means for the programme's direction.** H3 was the registry's strongest remaining candidate and it is now settled negative in the way that matters. The 1X2 football market has been examined from the match side, the tier side and the market side, and all three land in the same place: real but sub-margin signal. **New work should go to a different market, not a different angle on this one** — which is what `CLAUDE.md` has said since the founding study, now with three converging examinations behind it.

⚠️ **"Converging", not "independent", and the distinction is this session's own lesson applied one level up.** The three share a corpus, an era and overlapping models — H3's features include the pre-close prices, and H3's direct fit was measured as *equivalent* to the net's incidental signal, which is the opposite of independence. The four price ladders were correctly called "one result seen from four angles"; so is this. Convergence here means the same market resisted three different questions, not that three separate experiments agreed.

**Still true and unchanged:** the forward workflow is live and verified on a real runner (`tracsj/match-predictor`, default branch `master`); Pinnacle is gone from the 2026/27 schema; the exchange close replaces it going forward. Runner-only bugs and cold-cache timings are further down.

**A methods caveat that applies to every z-statistic quoted above.** All the shortening-rate tests use `sqrt(p(1-p)/n)`, which assumes bets are independent. They are not: this repo's own `bootstrap_ci` resamples **matchdays** precisely because same-day bets share news and market-wide moves. Clustering cannot overturn z = 7–14 (H1 in-sample, H3), but it plausibly matters for the two marginal results — Phase 6 at p = 0.018 and H1's out-of-sample at p = 0.011 — which are already the two labelled "narrow" and "inconclusive by floor". ~~**A day-clustered shortening test is queued as a methods item**, not run tonight.~~ **Run 2026-08-27, and neither marginal result survived it** — Phase 6 fell to p 0.154, H1's out-of-sample lower stratum to p 0.118. The prediction in this paragraph held on both counts: clustering did not reach the large z, and it did decide the two marginal ones. Item 2 below carries the tables.

**Two data boundaries found this session.** The exchange **pre-close** (`bfeh/bfed/bfea`) is absent from the results files entirely, arriving only through `fixtures.csv` — so there is no backward-looking exchange ladder, and `psh → psch` is the only historical one.

And **29 cells across 12 odds columns carry a price ≤ 1.0** — missing data wearing a number, invisible to `notna()` and converted by `nan_to_num` into a huge finite feature with no error and no NaN. Found as 10 rows of `b365h` by a prose note; **building the checker immediately found eleven more columns**, including `b365ca`, `maxca` and `avgca`, which are **1X2 closing** columns H1 and Phase 6 both priced ROI against. No reported number moved — a zero scores EV −1 and can never be a rule's argmax, and `min_odds` excludes it again — and `tests/test_price_sanity.py` now asserts that mechanism rather than trusting the row count. **Anything reading raw prices must filter `> 1.0`.**

**Next, in order**

1. ~~**Check Tuesday's scheduled run.**~~ **Answered 2026-08-27 — three scheduled runs fired and all three succeeded**, in 14m39s, 13m39s and 14m29s against a 120-minute timeout. They wrote `2026-08-18.csv` (3 rows), `2026-08-21.csv` (165) and `2026-08-25.csv` (5). Training on a 2-vCPU runner is a non-issue.

   **They landed in the wrong repository, which is the part worth knowing.** Publishing on 2026-08-27 rewrote the history into a new public `tracsj/match-predictor` and left those three commits in `tracsj/match-predictor-archive`, now private. They were cherry-picked across with their original committer dates preserved, because `grade.py` establishes provenance from `git log -1 --format=%cI` and a re-dated file is excluded from its own ledger; `predictions/README.md` names the archive and the three run ids. **The workflow was also never registered in the new repo** — pushing a file into `.github/workflows/` at repo-creation time does not trigger a scan, and Friday's cron would not have fired. A push touching the workflow file registered it. The archive's cron is disabled, so there is one live schedule again.

   **What the first 169 settled predictions say.** The net scores RPS **0.2110** against the exchange close at **0.2121** — nominally ahead, on 169 matches, which is far too few to mean anything. ROI reads positive in all four price columns on 66–102 bets, and only `b365_close` has an interval clear of zero (+0.36, [0.023, 0.639]) — one column of four at that sample size is what noise looks like. CLV is the number that moved when the null was corrected, and it is covered below.

2. ~~**Day-cluster the shortening-rate test.**~~ **Done 2026-08-27, and it decided both marginal results.** `src/eval/betting.py` gained `day_clustered_shortening_test`; `scripts/day_clustered_clv.py` runs it, gated on reproducing each recorded independent z before computing a clustered one. Both gates passed on all four checks.

   | result | bets | days | z indep | p indep | **z clustered** | **p clustered** | design effect |
   |---|---|---|---|---|---|---|---|
   | Phase 6, 2025-26 | 1,337 | 116 | 2.36 | 0.018 | **1.43** | **0.154** | 2.74 |
   | H1 out of sample, lower | 309 | 28 | 2.55 | 0.011 | **1.56** | **0.118** | 2.66 |
   | H1 in sample, lower *(control)* | 9,920 | 903 | 14.18 | ~0 | 13.43 | ~0 | 1.11 |

   **Neither marginal result survives; the direction of both is unchanged.** The recorded tables in `docs/PHASE6_RESULT.md` and `docs/H1_RESULT.md` stay as recorded, with the clustered result marked below them as a diagnostic.

   **The control is what makes the correction believable, and it found something.** All three arms carry about eleven bets per matchday, so cluster size is not the difference. Within-day correlation runs about **0.16** in the 2025-26 arms against **0.01** across the ten-season panel — an order of magnitude, in the one season both marginal results live in. A season whose overround tightens hardest is one where a day's prices lengthen together, so this is consistent with what `docs/H1_RESULT.md` already says about 2025-26's drift being the corpus's most extreme.

   **The forward ledger inherits the same test and cannot use it yet.** 84 bets over 5 matchdays. A cluster bootstrap over a handful of blocks estimates the error downward and returns a p *smaller* than the uncorrected one — which is the correction failing while looking like it worked, and is what the first version of this printed. There is now a 20-block floor, and the ledger prints blank until the forward record reaches it.

3. ~~**Read the ledger's "Schedule coverage" table after a few weeks.**~~ **Measured 2026-09-29, and the paragraph below was half wrong.** The Friday 17:30/18:00 kickoffs are unreachable, as it says (10 fixtures). But all 86 Friday 19:00/20:00 misses were lateness, which a cron change *does* fix. See the handoff above.

   *As written 2026-08-27:* There is a known structural gap and it is measured rather than assumed. The earliest observed Friday kickoff is **17:30 UK**, while the Friday run fires 18:15 UK under BST and takes ~20 minutes — so Friday early kickoffs can only ever be reached from *Tuesday's* snapshot, and whether that snapshot spans to Friday is not something one observation could settle. **No cron change fixes this**: the feed has exactly two states a week. If the table shows Friday-evening misses accumulating, the options are a cached model fast enough to fit between the 17:00 upload and a 17:30 kickoff, or accepting the gap and saying so.

4. **n-outcome harness generalisation** + move sport-specific code under `src/sports/football/`. ~23 lines across `metrics.py`, `net.py`, `baselines.py`, `betting.py`; `devig.py` and `split.py` already generalise. H2 forces this first, H4 needs the two-outcome case.

5. **H2 pre-registered, then run.**

6. **H1b, only if it earns a slot**: the 2012-15 seasons, never graded and never used for model selection. Reaching them requires relaxing `run_walk_forward`'s hardcoded `min_train_seasons=3`, which is a protocol change and belongs in a pre-registration rather than an improvisation after seeing a positive.

**Open threads worth knowing**
- `uv run python -c` is denied in `.claude/settings.json` on purpose, to push analysis into re-runnable files. It cost three extra steps this session and was worth it each time — the scripts are re-runnable.
- The `no-script-file-mutation.py` hook was **not** adopted here. Its promotion review is dated on-or-after 2026-09-07 and requires re-running corpus validation against this repo's own transcripts. Evidence for that review: the 2026-08-17 sessions used script-based file edits heavily.
- **`HxG`/`AxG` arrived in 2026/27** and the loader parses them away. Per-division, not universal (present B1, N1; absent EC). A genuinely new feature source and the first new one in a while.
- **Eight 2026/27 divisions are still 404 upstream** (D1, E1, E2, F1, G1, I1, I2, T1) and are re-memoised in `_missing.json` on every refresh until they publish. `refresh_current()` force-fetches them each run, so this heals itself — but a division silently missing from the ledger for weeks would look exactly like this, so check the refresh line in the workflow log.
- `new_league_fixtures.csv` covers 14 of the 16 extra countries and is **not** read yet, so the forward path serves the 22 main divisions only.

**⚠️ The correction that matters most, 2026-08-17 (third session): every CLV number this project has ever reported was tested against the wrong null.**

`docs/PREREGISTRATION.md` and the H1 pre-registration both test closing-line value against a mean ratio of 1.0 and a shortening rate of 50%. That assumes the pre-close and the close are on average the same price. **Measured, they are not** — Pinnacle's overround tightens toward kickoff in every season from 2015-16, so prices lengthen by default and a randomly chosen band-eligible selection shortens only **45–48%** of the time. The odds-matched null puts 0.5 outside both strata's intervals, and matched and unmatched nulls agree to within 0.002, so it is not an odds-mix artifact. Instruments: `scripts/clv_null_calibration.py`, `scripts/h1_odds_matched_null.py`, `scripts/h1_tier_nulls.py`.

Consequences, in order of how much they change:

1. ~~**Phase 6's headline reading is in doubt.**~~ **Settled the same day — the reading is withdrawn.** Pre-registered at `docs/PREREG_PHASE6_NULL.md` and run against a regenerated bet population that reproduced the published row exactly (1,337 bets, 0.9952, 0.4241 vs 0.4240) before any null was computed. Observed **0.4241 shortened against an odds-matched null of 0.3926**, 95% [0.3650, 0.4196] — above the interval, **+3.15pp at z = 2.36, p = 0.018**. Narrow, and it would not clear the p < 0.01 bar this project uses for claiming edge. All four pre-close ladders point the same way but are overlapping selections, not independent confirmations. **The ROI tables and the "rule lost money" conclusion are untouched**, and the superseded passages in `docs/PHASE6_RESULT.md` are marked in place rather than rewritten.
2. ~~**`CLAUDE.md`'s summary needs one clause revisited**~~ — **done.** The withdrawn clause, recorded here so the change is visible rather than silent: *"closing-line value at 0.9952, meaning its selections sat on the wrong side of the market's own movement."* The number stands and the "meaning" half is gone, replaced by the measured result. The rest of that paragraph — the RPS figures, the losses in every price column, and "do not treat 0.2076 as a near-miss to be closed with better features" — was never affected.
3. **H3 inherits the whole apparatus.** The drift measurement, the requirement to test CLV against a measured null, and the measured fact that `bfeh/bfed/bfea` — the exchange pre-close — is **absent from the historical corpus** rather than sparse, so `psh → psch` is the only backward-looking ladder that exists.

**Corrections to this board made 2026-08-17**
- **H3 is not "new ingest".** football-data already carries a pre-close and a closing price for the same match, so a first version costs zero new data. The `sportsbookreviewsonline` ingest buys the *true opening* line and should follow only if the free version shows something.
- **H2 is not three markets.** Of O/U 2.5, BTTS and correct score, only **O/U 2.5 is in the feed**. The other two need new ingest, so H2's "zero new data" applies to a third of what it claimed.

---

## The prior

Most entries here will die. That is the expected outcome, not a disappointment.

The football study finished at RPS 0.20765 against a market at 0.20291, with closing-line value of 0.9952 — behind the price, and on the wrong side of the market's own movement. A research sweep found the same result reported independently for tennis (Wilkens 2021; Kovalchik 2016; Lyócsa & Výrost 2018) and golf (Data Golf's own model, −0.92% ROI at a 0% EV threshold, concluding the market deserves more weight than they do).

**So the baseline expectation for every hypothesis below is: no edge.** This registry exists to find an exception efficiently and to make the search honest, not to assume an exception is there.

The deliverable is the testing machine plus honest findings. A dozen well-killed hypotheses and a harness trustworthy enough that a surviving result would be believable is a success.

## The count

**Configurations evaluated to date: 49.**

**Reconciled 2026-12-12: the count holds at 49.** The session fixed the refresh's failure handling. Four things ran, and none is a configuration:

| what ran | why it does not count |
|---|---|
| the re-run of the failed 12-11 forward run, and dispatched run 49010033676 | the settled configuration applied forward by the workflow, per the 2026-08-17 ruling below |
| `tests/test_refresh_fetch.py`, and the deliberate revert to delete-first that turned two of its tests red | plumbing: which files reach the corpus when a fetch fails. Fits nothing, scores nothing |
| a live `uv run python -m src.refresh` on the laptop | a data refresh. It selects nothing |
| the retry waits (5s, 20s) and the stale-for-extras rule | when and whether a file is fetched, chosen from one timeout's behaviour, never from results |

**Reconciled 2026-09-29: the count holds at 49.** The session was operational: the forward workflow's failure and the schedule behind it. Five things ran, and none of them is a configuration:

| what ran | why it does not count |
|---|---|
| `src.forward --as-of "2026-09-29 19:05"` (dry run) | the pre-registered configuration, with no rule scored and nothing written. It exercised the new drop-and-warn path |
| the 2026-09-29 dispatched forward run (2 predictions) | a scheduled-style retrain of the same configuration, per the 2026-08-17 ruling below |
| `scripts/forward_coverage_attribution.py` | audits which fixtures were never predicted and why. Fits nothing, scores nothing |
| `SAFETY_MARGIN = 15 min` in `src/forward.py` | decides which fixtures are *eligible* for prediction by clock time, and was chosen from grade/commit step timing, never from results |
| the four-and-four cron slots | when runs start, not what they predict |

**Reconciled 2026-08-27 (second session that day): the count holds at 49.** Nine things ran and none is a configuration. Named individually rather than summarised, because "nothing else was evaluated" is indistinguishable from having skipped the step:

| what ran | why it does not count |
|---|---|
| `scripts/forward_matched_null.py` | samples prices and fits nothing — the same class as `h1_odds_matched_null.py`, already ruled on below |
| `src/grade.py` — `measured_shortening_null` | measures the market's own drift over the forward rows. No model fitted |
| `src/grade.py` — `two_proportion_p` | a second statistic on the ledger's existing, unchanged bet population. A new cut, not a new evaluation |
| `scripts/day_clustered_clv.py` — Phase 6 arm | recomputes a statistic on Phase 6's **fixed, already-counted** bet population, gated on reproducing its published z first. The same ruling `phase6_null_reanalysis.py` already carries |
| `scripts/day_clustered_clv.py` — H1 out-of-sample arm | same, on a slice already counted as part of the H1 run |
| `scripts/day_clustered_clv.py` — H1 in-sample arm | **an explicit control.** It exists to *fail* to matter: if clustering could overturn z = 14.2 the correction would be too strong to believe |
| `scripts/h1_holdout_tiers.py`, re-run | a reproducibility check after `clv_report`'s signature changed. It printed its recorded numbers unchanged, which is the entire point |
| three grafted forward runs + three manual dispatches | the **settled** configuration applied forward by a workflow. The fixtures were chosen by a calendar, not by a search |
| three regenerations of `docs/FORWARD_LEDGER.md` | a machine-written record of the above. It selects nothing |

**None of them searched for edge**, and three actively hoped to find nothing: the in-sample control, the reproducibility re-run, and the odds-matching check whose useful answer was "this changes nothing." A control whose result nobody is hoping for cannot widen a search.

⚠️ **The one that came closest to counting, and the reasoning that kept it out.** `measured_shortening_null` changed the forward ledger's CLV reading from p 0.44 to a nominal p 0.031 — a sign flip, which is what an evaluation looks like. It still does not count: the bet population was fixed by a committed workflow before the null existed, the null is a property of the *market* rather than of any model, and no alternative was tried and discarded. What changed was the yardstick, not the search.

**+1 on 2026-08-17 (third session): the H1 tier-stratified run.** One configuration — inherited rule, inherited model, one pre-specified contrast — scored on CLV and ROI. It **passed its pre-registered test**, which is the first time anything here has. `docs/H1_RESULT.md` carries the tables and the diagnostics, and the diagnostics matter more than the verdict.

**Twelve other things ran that session and none of them counts.** Named individually rather than summarised, because "nothing else was evaluated" is indistinguishable from having skipped the step:

| what ran | why it does not count |
|---|---|
| `h1_coverage_probe.py` | counts price coverage and computes the bet floor's power arithmetic. Fits nothing, scores nothing |
| `h1_panel_check.py` | plumbing pre-flight driven by **random** probabilities. Prints no verdict; its numbers are noise by construction |
| `h1_diagnostics.py` — ordered logit arm | a deliberate null. The question is "would a dumb model do this too?", not "is this model better" |
| `h1_diagnostics.py` — anti-model arm | bets the **minimum**-EV outcome. Nobody hopes it wins; it exists to see the effect invert |
| `h1_diagnostics.py` — random-in-band arm | random selection. A control in the same sense as `random_bet_null` |
| `h1_holdout_coverage.py` | column presence only. No model |
| `h1_holdout_tiers.py` | **re-slices the settled Phase 6 run by tier.** Same configuration, same holdout, a question that run never asked — a new cut of an existing result, not a new configuration |
| `h1_odds_matched_null.py`, `h1_tier_nulls.py`, `clv_null_calibration.py` | prices only, no model fitted. They measure the **market**, like the exchange-vs-Pinnacle benchmark already ruled on above |
| `phase6_null_reanalysis.py` | recomputes a statistic on Phase 6's **fixed, already-counted** bet population. A new cut, not a new configuration — pre-registered at `docs/PREREG_PHASE6_NULL.md`, which says so |
| `h3_feasibility.py` | coverage and label balance. Fits nothing |
| `h3_zero_price_check.py` | counts non-positive prices. Fits nothing |
| `h3_vs_net.py` | compares two **already-scored** arms on a shared row set. Introduces no configuration |

The line that separates them from the H1 run itself: **none searched for edge.** A control whose result nobody is hoping for cannot widen a search, and counting it would overstate the search exactly as surely as omitting a real evaluation would understate it.

| family | n | detail |
|---|---|---|
| Elo tier-shift values | 11 | 0, 38, 50, 65, 71, 76, 85, 90, 100, 130, 160 |
| Net ablation variants | 8 | full, no team emb, no league emb, no embeddings, no goals head, single member, wide h=256, no dropout |
| Confidence thresholds | 8 | 0.34 … 0.70 |
| Dixon-Coles (Eredivisie) | 4 | two ξ × two lookbacks |
| Learning rates | 3 | 3e-3, 1e-3, 3e-4 |
| Feature sets | 3 | 7 rating, 49 all, 5 core without the moved flags |
| Sequence branch | 3 | none, GRU(32), GRU(64) |
| Training pools | 2 | panel-only, full 296k corpus |
| Confidence/CLV bucket analyses | 2 | RPS-vs-market by bucket, CLV by bucket |
| Tier-2 squad encoder arms | 2 | with / without |
| Phase 6 pre-registered run | 1 | |
| H1 tier-stratified CLV run | 1 | lower (tiers 3–5) vs upper (tiers 1–2), 2015-16 → 2024-25 |
| H3 line-movement run | 1 | CatBoost on the 3-way movement label, 60 features, holdout 2024/25 |

**Reconciled 2026-08-17 (second session): the count stays at 47.** Nothing was evaluated in the registry's sense. Three things ran that could be mistaken for evaluations, so each is named rather than left to inference:

1. **A forward dry run** trained the pre-registered `NetConfig` over three seeds and predicted 127 fixtures. Same configuration, and the fixtures were unplayed — no RPS, no PnL, nothing scored against an outcome. This is the retrain ruled on below.
2. **A grading dry run** on 400 resolved matches produced CLV and ROI figures across four price columns. The "model" was the **de-vigged exchange close itself** — a deliberate control, not a candidate. It placed zero bets into its own prices, which is the closed-form check that the price join is right. Its CLV of 1.13 is the look-ahead in the test harness announcing itself, exactly as it should.
3. **A benchmark comparison** measured overround and de-vigged RPS for Pinnacle, exchange and Bet365 closing on 16,875 matches. That measures *markets*, not model configurations, and it was forced by a vendor removing a column rather than chosen by looking at results.

None of the three searched for edge, so counting them would overstate the search as surely as omitting a real one understates it.

**⚠️ This count was seeded at ~38 and corrected to 47 on its first reconciliation.** `docs/PREREGISTRATION.md` disclosed 7 tier-shift values where 11 were actually swept, and the tier-2 arms and feature-set variants were never counted at all. The pre-registration is a frozen record and is deliberately **not** edited retroactively — this registry carries the live number, and the discrepancy is recorded here rather than smoothed over.

That correction is the step working as designed. The failure mode is never a dishonest entry; it is a configuration tried casually, found uninteresting, and never written down.

This number goes up for **every** configuration scored. Distinguishing a 2% edge from zero needs ~45,000 bets; the count is what stops a widening search quietly manufacturing one.

**Ruling, 2026-08-17: a scheduled forward retrain does NOT increment the count.** `src/forward.py` retrains on every run, but it retrains the *same* configuration — the `NetConfig` defaults fixed by `docs/PREREGISTRATION.md`, three seeds, `ALL_FEATURES` — on data that has grown by a few hundred matches. Nothing is being chosen, and a count that ticked up twice a week would stop meaning anything within a month.

What *would* increment it: changing the seed count, the feature set, the architecture, the betting rule, or the price column, in the forward path or anywhere else. If a run has to be made cheaper on CI, **use a bigger runner rather than fewer seeds** — the runner is free of consequence, the seed count is a configuration change.

**The price-ladder change is also not a configuration.** Moving from Pinnacle close to exchange close is forced by the vendor removing a column, not chosen by looking at results, and the replacement was measured as no softer before being adopted. It is a documented benchmark change and belongs in the record rather than the count.

## Status board

| ID | hypothesis | status | cost to first answer | file | notes |
|---|---|---|---|---|---|
| H1 | Lower-division football is less efficiently priced | **`settled` — SUPPORTED** (2026-08-17) | run, ~50 min | `H1-lower-division-inefficiency.md` → `docs/H1_RESULT.md` | 🟢 lower stratum CLV **1.0083**, 52.53% shortened, 9,920 bets, p<0.0001. **But** tier 5 (the thinnest market of all) shows nothing, ROI is worse than random, and the data was already seen. Supported by its test, unexplained by its mechanism |
| H2 | Derived markets (**O/U 2.5 only** — see below) | `proposed` | zero new data for O/U; new ingest for the rest | `H2-derived-markets.md` | reuses the Poisson head, which has never been graded for betting. Blocked on the n-outcome work |
| H3 | Line movement is predictable (pre-close → close) | **`settled` — SUPPORTED, and useless** (2026-08-17) | run, ~10 min | `H3-line-movement.md` → `docs/H3_RESULT.md` | 🟡 movement direction forecastable at **+4.27pp over a matched null, p 3e-12** — but the gain is **−0.15% of price against a 5.08% margin**, and it does **not** beat a match model's incidental signal (−0.52pp, p 0.65). A forecasting result, not a strategy |
| H4 | Betfair AU/NZ niche leagues (AFL, NRL, NBL, BBL) | `proposed` | new ingest, **source unverified** | `H4-exchange-niche-leagues.md` | best capacity-adjusted option — the exchange does not ban winners. The only one with a genuinely clean holdout |

**H2's scope was overstated on this board.** Only O/U 2.5 is in the football-data feed; BTTS and correct score are not there at all. **H3's cost was overstated too** — the pre-close and closing legs are both already in `matches.parquet`, so the free version needs no ingest.

Statuses run `proposed → pre-registered → running → settled`. A hypothesis may not move to `running` until its pre-registration is committed.

## Graveyard

Nothing settled yet beyond the founding study.

| what | verdict | where |
|---|---|---|
| Football 1X2, pre-registered betting rule | **dead** — lost in every price column, CLV 0.9952 | `docs/PHASE6_RESULT.md` |
| Confidence-threshold filtering | **dead** — deficit to market uniform across confidence; one positive cell was 296 bets with a CI spanning zero | `docs/PHASE6_RESULT.md` |
| Starting-XI squad encoder (tier 2) | **no measurable effect**, from an experiment that could only have detected one ~14× larger | `docs/TIER2_RESULT.md` |
| Elo tier-shift correction for promoted teams | **not shipped** — fixed the bias, corrupted the rating pool; the model learns it better from a flag | `src/features/ratings.py` (EloParams) |
| H3 — a model fitted directly to line movement | **no separable signal** — forecasts movement at +3.98pp over null, statistically indistinguishable from the match model's +4.50pp on the same rows (p 0.65). The market moves toward what a decent match model already thinks | `docs/H3_RESULT.md` |
| H3 as a staking strategy | **dead** — CLV gain −0.15% of price against a 5.08% pre-close overround | `docs/H3_RESULT.md` |

## Rules for an entry

Every hypothesis file in `docs/hypotheses/` states, before anything is run:

1. **The claim**, in one sentence, and what would falsify it.
2. **The rule** — thresholds, markets, staking, all fixed.
3. **Data provenance** — source, coverage, and whether the odds are opening, pre-close or closing. Undated odds cannot support a CLV claim.
4. **The holdout**, and whether the project has touched it before.
5. **Where it could be staked.** Kaunitz et al. made real money and were limited to $1.25 within months. An edge that cannot be filled is a finding, not a strategy.
6. **The expected outcome**, written down in advance.

Results are committed after the run whatever they say, and the count moves either way.
