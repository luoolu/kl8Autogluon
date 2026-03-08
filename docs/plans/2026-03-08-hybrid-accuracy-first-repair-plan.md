# Hybrid Accuracy-First Repair Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Repair the Hybrid Accuracy-First engine/reporting inconsistencies, strengthen backtest statistics, restore a clean automated test baseline, and ship a new release.

**Architecture:** Keep the current engine structure, but centralize engine metadata and tier rules in one source of truth. Add testable helper functions for signal matching and backtest summarization so report output and statistical claims are derived from code instead of hardcoded text.

**Tech Stack:** Python 3.11, unittest, pandas, numpy, scipy, git, GitHub CLI

### Task 1: Add failing regression tests for the engine helpers

**Files:**
- Create: `tests/test_accuracy_first_engine.py`
- Modify: `Tools/accuracy_first_engine.py`
- Test: `tests/test_accuracy_first_engine.py`

**Step 1: Write the failing tests**

Add tests for:
- CQ signal matching with truncated model names
- Tier thresholds rendered from shared config instead of hardcoded report text
- Backtest summary reporting exact active/eligible day counts and exact null p-values

**Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_accuracy_first_engine -v`
Expected: FAIL because helpers/constants do not exist yet.

**Step 3: Write minimal implementation**

Add shared constants/helper functions to `Tools/accuracy_first_engine.py` and make report logic use them.

**Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_accuracy_first_engine -v`
Expected: PASS

### Task 2: Repair report/backtest consistency

**Files:**
- Modify: `Tools/accuracy_first_engine.py`
- Test: `tests/test_accuracy_first_engine.py`

**Step 1: Write the failing tests**

Add tests for:
- `generate_report()` section text matches actual selection thresholds
- report/backtest uses the shared default backtest start date
- backtest summary includes coverage/eligible-day information

**Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_accuracy_first_engine -v`
Expected: FAIL on report metadata mismatch.

**Step 3: Write minimal implementation**

Replace hardcoded strings/window values with constants and derived summary rows.

**Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_accuracy_first_engine -v`
Expected: PASS

### Task 3: Restore broken existing tests after archive refactor

**Files:**
- Modify: `tests/test_prediction_analysis_v2_trends.py`
- Modify: `tests/test_prediction_analysis_v2_advanced_metrics.py`

**Step 1: Write/update the failing tests**

Update the module loader path to the archived script location or shared helper resolution.

**Step 2: Run test to verify the old failure is resolved**

Run: `python -m unittest tests.test_prediction_analysis_v2_trends tests.test_prediction_analysis_v2_advanced_metrics -v`
Expected: PASS

### Task 4: Update versioning and release documentation

**Files:**
- Modify: `RELEASE_NOTES.md`
- Modify: `pyproject.toml`
- Modify: `Tools/accuracy_first_engine.py`

**Step 1: Update versions**

Set the next release version and align engine/report strings.

**Step 2: Update release notes**

Document:
- report threshold consistency fix
- exact/stronger backtest significance method
- restored automated tests

**Step 3: Verify docs**

Run: `python Tools/accuracy_first_engine.py --date 2026-03-08`
Expected: generated report reflects new thresholds and backtest wording.

### Task 5: Full verification and release

**Files:**
- Modify: `Forecasted/kl8/2026-03-08/PRECISION_REPORT.md`
- Modify: `Forecasted/kl8/2026-03-08/daily_report.json`

**Step 1: Run the full verification set**

Run:
- `python -m unittest discover -s tests -v`
- `python Tools/accuracy_first_engine.py --backtest --backtest-start 2025-12-01`
- `python Tools/accuracy_first_engine.py --date 2026-03-08`

**Step 2: Commit**

Commit the repaired code, tests, docs, and regenerated artifacts.

**Step 3: Push and release**

Push branch, create tag, push tag, and publish GitHub release with the updated release notes.
