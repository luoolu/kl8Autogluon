# KL8 40% / 45% Daily Tracker Implementation Plan

> **For agentic workers:** Implement separate analysis, ledger and pipeline tasks with tests first; use an independent whole-change review before committing.

**Goal:** Test whether past method performance can select tomorrow's high-density pools, publish today's methods and strict intersections, and preserve the first recommendations for later draw settlement.

**Architecture:** Reuse E146's validated 20-number pools and fixed rules. Separate pure analysis from an atomic, issue-keyed daily ledger; integrate the report after the pipeline's full method summary. Evaluate the user's observation in an append-only E147 experiment with random controls selected from the same daily eligible pools.

**Tech Stack:** Python 3.11, existing SciPy, pytest, JSON and Markdown; no new dependency or model training.

**Spec:** User request and clarification on 2026-09-23: combine `YESTERDAY_HITS.md` probability/frequency/trends, identify 40%+/45%+ methods in advance, provide intersection numbers, and track independently in the daily pipeline. This extends existing report infrastructure; no unverified SOTA promotion.

## Constraints and review focus

- 40% / 45% means at least 8 / 9 hits in a 20-number pool.
- Use issue order; missing predictions consume the draw window but are not zero hits.
- Markdown leaderboards are censored: recompute denominators from complete JSON pools and draws.
- Collapse identical pools; distinguish strict intersections from vote lists and same-pool aliases.
- Select before reading the target outcome; historical metadata checks do not prove prospective custody.
- Freeze first choices; late/backfill records cannot enter local pre-draw performance.
- Preserve all unrelated existing user edits and version/release work.
- Tests cover missing draws, target-date leakage, empty intersections, duplicate aliases, changed sources on rerun, corrected outcomes, and pipeline failure isolation.

## Task 1 — analysis

Files: `Tools/high_hit_daily_analysis.py`, `tests/test_high_hit_daily_analysis.py`.

- [x] Write and run failing behavior tests for draw windows, source dates, intersections, eligibility and leakage.
- [x] Implement `build_analysis(data_csv, forecast_dir, target_date) -> dict` using E146 helpers.
- [x] Include preset `shrink40_14` / `freq45_14` primary and distinct top-three pools, 7/14/30 statistics and trend; freeze their common eligible pool universe.
- [x] Preserve source hashes, source exclusions, complete Markdown provenance and archive replay with matched controls.
- [x] Verify targeted tests and real 2026-09-23 analysis.

## Task 2 — first-choice ledger and reporting

Files: `Tools/high_hit_daily_tracker.py`, `tests/test_high_hit_daily_tracker.py`.

- [x] Write and run failing tests for immutable reruns, exact-issue settlement, empty sets, late entries, outcome conflicts and same-K random controls.
- [x] Implement pure `update_history(history, analysis, draws, now)`; compare frozen hashes and preserve first timestamps.
- [x] Settle primary pools, shortlists and strict intersections; calculate same-universe random K-pool expectations only after the draw.
- [x] Generate daily `HIGH_HIT_40_45.md` / JSON and root `HIGH_HIT_40_45_TRACKER.md` / history JSON atomically under a directory lock.
- [x] Run today's CLI and verify idempotent frozen content.

## Task 3 — pipeline and research

Files: `Tools/run_daily.py`, `tests/test_run_daily_high_hit_tracker.py`, `docs/HIGH_HIT_METHODS.md`, `experiments/e147_high_hit_selector/`.

- [x] Test the real pipeline with the subprocess boundary replaced; require summary → method statistics → new tracker → publication, KL8 only.
- [x] Pass the resolved date, draw CSV and forecast directory to the CLI; log failures while continuing independent reports.
- [x] Document commands and record semantics.
- [x] Compare seven fixed causal selectors × top1/top3 using equal-K, same-day eligible-pool random controls, issue bootstrap and a 56-test BH family. Treat all historical results as exploratory.

## Completion

- [x] Independent code and statistical review, then resolve material findings (33 focused tests; issue/date mismatch isolation, historical report refresh and first-publication scope verified).
- [x] Run `.venv/bin/pytest tests/ -q` and Ruff for changed Python files: 972 passed, 3 skipped in 248.13s; Ruff clean.
- [x] Prepare the explicit commit scope: only this task's code, tests, docs, new reports and E147 artifacts; publish under repository policy. Existing release/version work and unrelated edits stay unstaged.
- [x] Append E147 context to auto-memory; no edits to prior experiments or entries.

This is a reporting/tracking extension with unproven predictive gain, not a new predictor family, SOTA promotion or major pipeline replacement. Use a normal feature commit; preserve the user's pending 4.70.0 release work.
