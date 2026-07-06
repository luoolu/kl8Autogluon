# Release Notes — v4.51.0 (E115 high-density decorrelated multi-pool + newest TSFM audit)

**Release date**: 2026-07-06

## Summary

Per the user's paperswithcode-driven ask — *raise the observed frequency of 50%+ (even 60%+) hit-rate recommendations, with SMALLER pools whose hit density beats the size-20 track* — this release ships the only honest lever that exists once the numbers are confirmed i.i.d.: a **combinatorial variance lever**, not a predictive one.

1. **Two more top TSFMs audited, both no-edge.** Continuing the E112 line, Moirai-2.0-R-small (GIFT-Eval MASE #1 class, multivariate) and Sundial-base-128m (generative flow-matching) each ran a 100-target, no-leakage walk-forward on the issue axis (E95). Both showed no advantage — the 16th and 17th independent confirmation that KL8 per-number draws are i.i.d. Neither enters production.
2. **High-density decorrelated multi-pool (E115).** `Tools/high_density_pools.py` builds **N pairwise-disjoint size-12 pools** and reports exact hypergeometric tail probabilities. A single size-12 pool has `P(hit-rate ≥ 50%) = 4.04%` (vs 0.47% for size-20); N disjoint pools multiply the miss probabilities so `P(at least one pool ≥ 50%) = 1-(1-p)^N ≈ 18.61%` for N=5 — ~39× the single size-20 pool. Wired into `run_daily.py` (kl8 only).
3. **Honest by construction.** Expected hit-rate is fixed at 25%; what improves is the *observed frequency* of 50+/60+ pools (variance), never EV. Numbers stay i.i.d.; pool composition carries no edge — hotness is used only as a deterministic, reproducible ordering key.

> **Honest scope**: KL8 per-number draws remain statistically indistinguishable from i.i.d. Bernoulli(0.25) (E89/E90/E101/E102/E112/E115). KL8 long-run return ≈ 71%; every construction here is net-negative EV. Generative TSFMs cannot extract signal from a fair draw either — the foundation-model audit line closes here.

## 1. Newest foundation-model audit (E115)

`experiments/e115_new_foundation_models/` (research; `results/*_scores.json` and `.venv_*` gitignored):

- **Moirai-2.0-R-small** (`Salesforce/moirai-2.0-R-small`) — decoder-only, quantile loss, multi-token, multivariate 80-series. Reused the E112 harness and issue-axis draws. **No edge** (score 0.230, below random).
- **Sundial-base-128m** (`thuml/sundial-base-128m`) — flow-matching generative; sample mean = event probability for a 0/1 target. **No edge** (0.2495; CI covers 0.25).
- Full write-up in `results/ANALYSIS.md`. Same no-leakage contract as E112 (context strictly before target, issue axis per E95).

## 2. High-density decorrelated multi-pool (E115)

`Tools/high_density_pools.py`:

- **Exact hypergeometric primitives** (integer `comb`, no scipy): `p_rate_ge(size, rate)` = `P(hit-rate ≥ rate)` for a fixed pool; `p_any(probs)` = `1 - Π(1-p)` (conservative lower bound — disjoint pools are actually negatively correlated).
- **Decorrelated split**: `build_disjoint_pools` sorts numbers by today's all-method vote count and round-robins them into N pairwise-disjoint size-12 pools, capping at the 80-number universe (never duplicates a number). Ties break by ascending number → reproducible.
- **Output**: `Forecasted/kl8/<date>/HIGH_DENSITY_POOLS.md` + `high_density_pools.json`.

| Pool size | P(≥50%) | Lever |
|---|--:|---|
| 20 (legacy track) | 0.47% | baseline |
| 12 (this release) | **4.04%** | smaller pool = higher tail |
| 5 × disjoint size-12 | **18.61%** | 1-(1-p)^5 ≈ 39× baseline |

174-day historical replay backs the theory: observed `P(any ≥ 50%) = 19.0%` (33/174) vs theoretical 18.61%; `≥ 60%` observed 0.6% vs theoretical 0.56% — a near-perfect match, with the closed form a conservative lower bound.

## 3. Daily pipeline

- `run_daily.py` now invokes `high_density_pools.py --date <target>` for kl8 after the MULTI_50_TRACKER step.
- 2026-07-06 report backfilled with `HIGH_DENSITY_POOLS.md` (the 05:27 run predated the wiring).

## Validation

- **Full suite: 536 passed, 2 skipped** (`.venv/bin/pytest tests/ -q`), incl. 8 new tests in `tests/test_high_density_pools.py` (closed-form vs brute-force hypergeometric, pool disjointness, round-robin spread, 80-number cap, honest report block).
- **ruff clean** on all new/changed files.
- **Smoke**: `high_density_pools.py --date 2026-07-06` → `5×size-12 pools; P(any≥50%)=18.61%` written successfully.
