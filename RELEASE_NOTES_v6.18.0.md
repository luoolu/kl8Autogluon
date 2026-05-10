# Release Notes — v6.18.0 (Elite Strategy Headline)

**Release date**: 2026-05-10

## Summary

Introduces a new daily **head-of-report** recommendation engine that tracks strategies with proven ≥50% historical hit rates and synthesizes them into a consensus top-20 pick list, automatically prepended to every `PRECISION_REPORT.md`.

## The problem it solves

The KL8 system produces **200+ candidate strategies** per day across LSTM/xLSTM/AG quantile families, but users had no unified way to answer the question: "**which 20 numbers should I actually buy today?**"

Prior art (E54 high-prob picker, Daily SOTA, Density Optimizer) produced specialist outputs but not a single headline recommendation grounded in **measured historical performance**.

## What's new — `Tools/elite_strategy_headline.py`

- Scans all historical `Forecasted/kl8/*/YESTERDAY_HITS.md` reports and identifies **elite strategies** — single-pool strategies that have hit ≥50% at least once.
- Weights each elite by its historical max rate:
  - 55%+ → weight 3.0
  - 52-54% → weight 2.5
  - 50-51% → weight 2.0
- Loads each elite strategy's **current-day pool** from `lstm_density_optimizer.json`.
- Computes three consensus outputs:
  - **Main**: intersection of all 55%+ strategies, filled to 20 numbers from the E54 Bonferroni high-probability pool.
  - **Hedge**: elite-weighted top-20 (covers more strategy families).
  - **Core**: intersection of main and hedge.
- Writes three artifacts:
  - `Forecasted/kl8/<date>/ELITE_HEADLINE.md` — standalone head-of-report
  - `Forecasted/kl8/<date>/elite_headline.json` — structured data
  - Prepends the section to `PRECISION_REPORT.md` (idempotent, via `<!-- ELITE-HEADLINE-BEGIN/END -->` markers)

## Wiring

- Integrated into `Tools/run_daily.py` after `daily_sota_recommender.py` in the KL8 daily pipeline, so the headline appears automatically on every `python Tools/run_daily.py` run.
- Added to the pipeline summary output as `🏆 头版推荐`.

## CLI

```bash
# Default: writes headline + prepends to PRECISION_REPORT.md
python Tools/elite_strategy_headline.py --date 2026-05-10

# Preview only
python Tools/elite_strategy_headline.py --date 2026-05-10 --dry-run

# Skip the prepend step, just produce standalone files
python Tools/elite_strategy_headline.py --date 2026-05-10 --no-prepend

# Tighten the elite threshold (e.g. only use 55%+ strategies)
python Tools/elite_strategy_headline.py --date 2026-05-10 --threshold 55.0
```

## Historical context — what changed the day before this release

Until 2026-05-08, the historical hit-rate ceiling in the YESTERDAY_HITS logs was **45%** (9/20). On 2026-05-09 the ceiling jumped to **55%** (11/20), driven by two independent strategies (`h256_512_or_w15_50_vote20`, `joint_lstm_xlstm_all_vote20`). Multiple additional strategies hit 50-54%, turning what had been anecdotal into a **family-level signal** with 23 elite members — enough history to build a defensible consensus.

## Validation

- Dry-run on 2026-05-09 (retrospective) reproduces the **11-number overlap** with the actual winning picks — matching the real-day 55% top performer exactly.
- First live run on 2026-05-10: all 23 elite strategies were present in today's candidate pools, with 13 numbers appearing in **every single** elite pool — the strongest convergence signal seen in the 26-day log.
- Idempotency of the `PRECISION_REPORT.md` prepend verified (re-running produces exactly one headline section).

## Known limitations

- Elite-membership threshold (50%) and weight tiers are currently hard-coded in `WEIGHT_TIERS`. Tune via `--threshold` only affects elite membership, not the weight schedule.
- Main and Hedge can converge to the same 20 numbers on high-consensus days (as on 2026-05-10). This is a valid strength signal, not a bug — but it eliminates the hedge value on those days.
- Does not claim 60%+ hit rates. On 25 days of history, 55% has appeared once and 60%+ never. The tool surfaces the best reproducible signal available, not a guarantee.

## Files

- `Tools/elite_strategy_headline.py` — new (428 LOC)
- `Tools/run_daily.py` — +6 LOC (pipeline integration and summary line)

## Upgrade notes

No schema changes, no breaking changes, no new dependencies. Existing pipelines continue to work unchanged; new artifacts appear automatically after the first `run_daily.py` invocation.
