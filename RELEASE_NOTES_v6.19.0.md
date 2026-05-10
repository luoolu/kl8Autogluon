# Release Notes — v6.19.0 (Issue-Axis + NF Echo Filter + Cross-Model Synthesis)

**Release date**: 2026-05-10

## Summary

Three independent features shipped together, plus the foundation refactor that one of them depends on:

1. **Issue-axis refactor** — use KL8's native `issue` field as the canonical time clock across the entire pipeline, fixing multi-day calendar gaps (春节 ~11 days, 国庆 ~5 days) that had been distorting LSTM window alignment, AG lag-feature inference, and "yesterday" lookups.
2. **NeuralForecast persistence-echo filter** — drop NF rows whose top-20 predictions exactly equal the previous draw, a known NF failure mode on sparse Bernoulli targets.
3. **DLT/SSQ high_quality sync** — align both lottery pipelines with KL8's E96 full 11-model preset.
4. **Daily SOTA cross-model synthesis** — add an action pool that aggregates top-20 picks from AG + sparse + NeuralForecast + LSTM + xLSTM into one view showing which numbers are agreed on across independently-trained model families.

## Commits bundled in this release

| SHA | Type | Summary |
|---|---|---|
| `1c118db` | refactor | `refactor(time-axis): use KL8 issue number as canonical clock across pipeline` |
| `49a96c2` | feat | `feat(dlt,ssq): enable full high_quality preset (E96 sync with kl8)` |
| `5ff4a16` | feat | `feat(nf,sparse): issue-based time axis + NF persistence-echo filter` |
| `9a5fffe` | feat | `feat(daily-sota): cross-model synthesis action pool from named files` |

## 1. Issue-axis refactor (foundation)

### Problem

KL8 draws happen (almost) daily, but there are two structural multi-day gaps every year:
- 春节: ~11-day break
- 国庆: ~5-day break

If the pipeline sorted and indexed by `date`, those gaps turned into pseudo-holes in the time-series — LSTM windows got misaligned, AG's internal lag inference saw false periodic structure, and "yesterday" lookups skipped the gap instead of finding the previous drawing.

### Fix

Adopt `issue` (canonical KL8 sequential identifier, e.g. `2026119`) as the model clock. `issue` is gap-free regardless of calendar breaks.

### Files touched

- Core analysis / engine: `Tools/accuracy_first_engine.py`, `precision_selector.py`, `stats_analyzer.py`, `hot_cold_overdue.py`, `binary_space_analyzer.py`, `kl8_meta_predictor.py`
- Deep learning: `Tools/lstm_predictor.py`, `xlstm_predictor.py`
- Batch backtest: `Tools/batch_backtest_expanded.py` (AG `_ts_index` now uses int64 issue numbers, no more synthetic `2000-01-01` daily calendar)
- Reporting: `Tools/yesterday_hit_report.py` — new `find_previous_draw_date()` helper; "yesterday" now means previous **issue**, not previous calendar day
- AutoGluon KL8 pipeline: `kl8Forecasting/kl8_forecasting.py` — `freq='ns'` so `issue + 1` is the next step
- New test: `tests/test_kl8_autogluon_time_index.py`

Backward-compatible: modules fall back to `date` sort when an `issue` column is absent (legacy callers).

## 2. NeuralForecast persistence-echo filter

### Problem

On sparse Bernoulli targets (KL8 0/1 series with ~0.25 rate), NeuralForecast models sometimes converge to simply copying the last observation — the top-20 predictions end up exactly equal to the most recent drawing. Including these "echo" rows in the daily ensemble would pollute the vote with yesterday's numbers.

### Fix

New helpers in `Tools/neural_forecast_predictor.py`:

- `last_draw_numbers(binary)` — extract last row's set of drawn numbers
- `filter_persistence_echo_models(scores_by_model, last_draw)` — drop rows whose top-20 exactly matches `last_draw`, returning `(filtered_scores, echoes_dropped)`

The `echoes_dropped` list is surfaced for monitoring (how often this triggers).

### Other NF changes in the same commit

- `_build_long_dataframe()` now accepts optional `time_index: Sequence[int]` so NF's `ds` column carries real issue numbers
- `fit_predict_neural_forecast()` passes `freq=1` to `NeuralForecast(...)` so the predicted step is `last_issue + 1`
- New loader `load_kl8_binary_matrix_with_issues()` returns `(binary, dates, issues)`

Parallel changes in `Tools/sparse_stat_predictor.py` (same time-axis alignment, no echo filter there).

## 3. DLT/SSQ high_quality sync

Both `dltForecasting/dlt_forecasting.py` and `ssqForecasting/ssq_forecasting.py` previously excluded `AutoETS` and `DynamicOptimizedTheta` from the AG high_quality preset. Now aligned with KL8 E96 (2026-05-04) — no model exclusions.

Note: on KL8 binary sparse series these 2 models degrade to SeasonalNaive fallback, but DLT/SSQ targets are denser so classical statistical decomposition may contribute. Behavior on KL8 itself is unchanged (empirically identical weighted-ensemble output observed 2026-05-05).

## 4. Daily SOTA cross-model synthesis

`Tools/daily_sota_recommender.py` now reads top-20 picks from each named prediction artifact independently:

- `predictions.csv` (AutoGluon quantiles)
- `sparse_scores.csv` (Croston / NPTS / etc.)
- `nf_predictions.csv` (NeuralForecast)
- `lstm_predictions.csv`
- `xlstm_predictions.csv`

Each source contributes a `Counter` over the 1–80 number range; the recommender output surfaces leaders so you see at a glance which numbers agree across model families vs which are concentrated in a single predictor.

New helpers: `_parse_int`, `_top_numbers`, `_fmt_count_leaders`, `_load_ranked_rows`, `_load_sparse_top_rows`. New constant `ACTION_POOL_SIZE = 20`.

Test: `test_render_includes_named_file_cross_model_synthesis` in `tests/test_daily_sota.py`.

## Validation

- Full test suite green at every commit: **223 passed, 2 skipped** (`pytest tests/`).
- New tests specifically cover:
  - KL8 AG + batch backtest use issue numbers as time axis (`test_kl8_autogluon_time_index.py`)
  - NF long-dataframe `ds` column is integer issue numbers (`test_neural_forecast_predictor.py::test_long_dataframe_uses_issue_numbers_as_time`)
  - NF echo filter drops last-draw copies (`...::test_filter_persistence_echo_models_drops_last_draw_copy`)
  - Sparse predictor timeseries dataframe uses issues (`test_sparse_stat_predictor.py::test_sparse_timeseries_dataframe_uses_issue_numbers`)
  - Daily SOTA renders cross-model synthesis section (`test_daily_sota.py::test_render_includes_named_file_cross_model_synthesis`)

## Compatibility

- No breaking changes. All refactored loaders fall back to `date` sort when an `issue` column is missing.
- No new required dependencies.
- `Data/kl8_data.csv` has always contained an `issue` column — no migration needed.

## Upgrade notes

Re-running the daily pipeline after this release will produce slightly different predictions for any model whose behavior depended on the previous synthetic calendar (LSTM window alignment, AG lag features, NF ds ordering). This is the intended correctness fix, not a regression — predictions on issues adjacent to 春节/国庆 in particular should now be more accurate.

## Files

- 17 files changed across the 4 commits (12 + 2 + 4 + 2 minus overlap = 17 unique)
- Inserted: ~660 lines
- Removed: ~60 lines
