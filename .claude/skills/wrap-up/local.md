# wrap-up — local to match-predictor

What is particular to this repo. The global wrap-up skill (`~/.claude/skills/wrap-up/SKILL.md`) holds the shared steps and reads this file first.

## Adjustments

### Step 3 (stale scan)

Run `find . -maxdepth 1 -name "*.md" | sort` and `ls docs/*.md`. Known-persistent (skip): `CLAUDE.md`, `README.md`, `PROGRAMME.md`, any `PREREG*.md` (the original `PREREGISTRATION.md` plus per-hypothesis ones like `PREREG_PHASE6_NULL.md` — all frozen records, never edited retroactively), `FORWARD_LEDGER.md` (machine-written by the forecast workflow — never edit it by hand), and any `*_RESULT.md`. For each other file, ask the user: delete, move to the right subfolder, or keep with an explicit note added to CLAUDE.md. Do not silently skip or auto-delete.

**Check the code too, not only the docs.** Where this session touched code, read its comments and docstrings against what it now does. A `betting.py` docstring advertising a Kelly simulation that never existed, or a `src/grade.py` comment saying *"No cron change fixes this"*, cannot fail a test, because each is a claim rather than a behaviour.

### Step 4 (brief)

*the step whose absence is invisible until the next session opens cold.*

 Update the **"Where we are — read this first"** section at the top of `docs/PROGRAMME.md`: what was finished, what is next in order, and any open thread a fresh session would otherwise rediscover.

 It goes there rather than in a plan file because plan files live in `~/.claude/plans/` under generated names — there are dozens, and no future session has a reason to guess which one is this project's. `docs/PROGRAMME.md` is pointed at from `CLAUDE.md`, which auto-loads, so it is actually reachable.

 Write it for someone with no memory of the session. "Continue where we left off" is not a brief; the next concrete action, with the file it touches, is.

### Step 5 (commit)

Stage and commit any changes made during wrap-up. Scope every commit with a `--` pathspec after the `-m` flags; never `git add .`. For a multi-line message, Write to the scratchpad and use `git commit -F` — inline multi-line `-m` breaks on apostrophes. Run `git status` in **both** the project repo and `~/.claude/`.

## Extra steps

Each gets a line in the completion report.

### Registry reconciliation — after step 1

*the project-specific step, and the one most likely to be skipped.*

List every hypothesis, model configuration, feature set, threshold or market variant **evaluated this session**, including ones abandoned after a single look. For each, confirm it appears in `docs/PROGRAMME.md` and that the running count is incremented.

The risk is not a dishonest entry. It is a configuration tried casually mid-session, found uninteresting, and never written down — which quietly understates the search and inflates whatever eventually survives it.

**Most of this step's real work is arguing things DOWN, not up** — three sessions running, so expect it. Dry runs, grading controls, benchmark measurements, null arms and re-slices of a settled result all look exactly like evaluations in a log. **The question that settles every one of them is what the thing was *searching for*.** A control whose result nobody is hoping for cannot widen a search. A re-slice of an existing run by a new dimension is a new cut, not a new configuration. Prices measured without a model fitted are a fact about the market.

**Never record the outcome as a bare "nothing else was evaluated"** — that is indistinguishable from having skipped the step. Enumerate what was considered and why each does not count, in a table in `docs/PROGRAMME.md`. The 2026-08-17 third session ran **eight** such things beside one real evaluation, and the table naming them is the record that the count of 48 is honest.

Then check: does any hypothesis whose status is `running` now have a result? Move it to `settled` with a link, or to the graveyard.

### Test suite — before step 3

Run `uv run pytest -q`. The harness self-tests are what make every number in this repo trustworthy: the cheater probe, the poisoned-split leak guard, the closed-form margin check, the published-band check on the market. **A failure here is not flaky — it means something real broke.** Do not close a session on a red suite without saying so explicitly.

## Done means

The wrap-up is complete when all of the following hold, checked rather than assumed:

- `uv run pytest -q` is green, or the failure is stated explicitly in the closing message.
- `git status` is clean in **both** `match-predictor` and `~/.claude/`.
- Every configuration evaluated this session appears in `docs/PROGRAMME.md`, and its running count moved by the right amount.
- The "Where we are" section names a **concrete next action and the file it touches**, not a topic.
- No `## Staging` section exceeds a handful of entries.
