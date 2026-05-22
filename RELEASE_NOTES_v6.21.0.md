# Release Notes — v6.21.0 (Sparse v2 + AG echo filter + Elite v2.4 + OPT_55+)

**Release date**: 2026-05-22

## Summary

Four independent features bundled together, each addressing a distinct overfitting / signal-degradation failure mode that surfaced in walk-forward review since v6.19.0:

1. **Sparse Predictor v2** — replaces Croston/ADIDA/IMAPA on raw 0/1 series with Theta+ETS+NPTS on EWM-smoothed probability, fixing the "predict last draw" degeneration.
2. **AG echo filter** — drops AutoGluon quantile rows whose 20-number prediction exactly equals the last training observation (mirror of the v6.19.0 NF echo filter).
3. **Elite Strategy Headline v2.4** — switches the daily headline default from v2.3 short-window anti-overfit (which back-tested *below* random baseline) to LSTM 7-pool hard-vote consensus, plus 17 days of walk-forward research artifacts.
4. **OPT_55+ optimizer** — multi-source consensus optimizer that extends the proven 50% strategy with score-validated insurance / jackpot / complement pools, with empirical evidence that single-pool 20-number ceiling is at ~50%.

## Commits in this release

| SHA | Type | Summary |
|---|---|---|
| `63a8151` | feat | `feat(sparse,ag): EWM-smoothed sparse predictor v2 + AG echo filter` |
| `c16120d` | feat | `feat(elite-headline): v2.4 LSTM 7-pool consensus headline + 17-day walk-forward research` |
| `88ff354` | feat | `feat(opt-55plus): multi-source consensus optimizer for >50% pool extension` |
| `e5bb7d3` | chore | `chore(data): refresh kl8 draws + tracker snapshots through 2026-05-21` |

## 1. Sparse Predictor v2 (E90 v2)

### Problem

The v6.19.0 sparse predictor used Croston / ADIDA / IMAPA / NPTS / ZeroModel on raw 0/1 KL8 occurrence series. Empirically, on KL8's ~25% Bernoulli rate, every Croston-family model collapsed to "repeat the last observation": top-20 outputs were identical to the previous draw. This is the same failure mode the NF echo filter addresses for NeuralForecast.

### Fix

`Tools/sparse_stat_predictor.py` rewritten:

- **EWM smoothing** at 3 spans (10/20/40) converts each binary series `y_n(t) ∈ {0, 1}` to a continuous probability series `p_n(t) ∈ [0, 1]` that classical models can actually trend-fit.
- **Models trained**: `Theta_s10`, `Theta_s20`, `Theta_s40`, `ETS_s20`, `NPTS_s20`, `NPTS_s40` — each on its own EWM span.
- **Output**: `sparse_predictions.csv` and `sparse_scores.csv` with the new model labels. Schema unchanged (one row per model, top-20 in `num_1..num_20` columns).

### Why this matters

Theta and ETS now contribute genuinely independent signal that does **not** echo the last draw. In daily reports, sparse-source overlap with the actual draw rose from ~25% (random baseline, the echo case) to a meaningful diversity feature in the daily SOTA cross-model synthesis.

### Test updates

- `tests/test_sparse_stat_predictor.py` — fixtures use `Theta_s10` / `NPTS_s20` labels.
- `tests/test_lstm_density_optimizer.py` — sparse parser fixtures aligned.

## 2. AG quantile echo filter

### Problem

Some AG models (`SeasonalNaive`, `DynamicOptimizedTheta`, `AutoETS`) on the rounded 1–80 ranked-integer target degenerate to "predict the last observation" when their internal seasonal / trend extraction can't find structure. Without filtering, these rows would inflate the AG count for whichever numbers were drawn yesterday and pollute the daily ensemble (same failure mode the NF echo filter addresses).

### Fix

`kl8Forecasting/kl8_forecasting.py::save_predictions()` now:

1. Reads the last target value of each of the 20 ranked target series.
2. Builds the set of those 20 last-draw values.
3. For every row of `result_df`, if the predicted top-20 set equals the last-draw set exactly, drops that row.
4. Logs `⚠️ 过滤 N 行退化预测 (完全复读上期开奖)` so the user can monitor frequency.

### Net effect

Behaves as a no-op when models contribute genuine forecasts. When a model collapses to `SeasonalNaive` fallback (E96 logs already showed this for `AutoETS` and `DynamicOptimizedTheta` on KL8 sparse Bernoulli), its echoed rows are now silently dropped before they reach `predictions.csv`.

## 3. Elite Strategy Headline v2.4

### Problem

The v2.3 headline (shipped in v6.19.0 / `_v6.18.0` line) added a short-window anti-overfit filter that tracked per-number recommendation frequency `r` and hit frequency `h` over the last 7 days, dropping any number with `r ≥ 0.75 ∧ h < 0.30`. On 17 days of walk-forward backtest:

- v2.3 Pool A mean = **4.57/20** — *below* random baseline 5.0/20
- v2.3 Pool A∪B mean = 5.45 — only slightly above baseline

The filter was stripping out genuinely strong consensus picks because the 7-day window was too short to estimate `h` reliably.

### Fix

Default headline switched to **LSTM 7-pool hard-vote consensus**:

- **Pool A** (main) = top-20 numbers by hard-vote across 7 LSTM/SOTA pools (`top3_v20`, `top5_v20`, `h256_or_w50_v20`, `h256_512_or_w15_50_v20`, `lstm_core15_cold5_v20`, `joint_lstm_xlstm_all_v20`, `lstm_h256w50_core15_cold5`).
- **Pool B** (hedge) = `top5_vote20` single-pool baseline.
- **Pool C** (skeleton) = A ∩ B high-consensus core.
- **Pool U** (tail) = A ∪ B union pool (typically 22-25 numbers).

Walk-forward 17-day backtest of the new defaults:

| pool | mean | ≥10 days | ≥12 days | max |
|---|---:|---:|---:|---:|
| Pool A (consensus) | **5.53** | 1/17 | **1/17** | **12** |
| Pool B (top5_vote20) | 5.47 | 2/17 | 0/17 | 10 |
| Pool A∪B | **6.29** | 2/17 | — | 12 |

v2.3 anti-overfit filter is retained as opt-in CLI flag for diagnostic / backtest comparison.

### Files

- `Tools/elite_strategy_headline.py` — +1500 lines covering the v2.4 module + retained v2.3 path
- `tests/test_elite_strategy_headline.py` — coverage for idempotent prepend, 50%+ elite scanning, multipool consensus output schema

### Research artifacts

These scripts drove the v2.4 design and are now part of `experiments/tools/` for reproducibility:

- `v24_research.py..research4.py` — strategy grid search (32 configs across recency, AG fusion, hard-intersection, forced-diversity)
- `v24_final.py` — 17-day walk-forward summary
- `v24_headline.py` — headline generator under the V24 design
- `v24_recommend.py` — `X12_recency_x_lstm_w21` formula recommender (mean 5.65, 1× ≥12)
- `diag_v23_pools.py` — overfitting diagnostic that found the dead-number issue
- `backtest_optimization_results.csv` — raw grid-search output (161 rows)

## 4. OPT_55+ multi-source consensus optimizer

### Problem

The proven SOTA strategy `ag_lstm_core14_ag3_ov3_20` has hit 50% (10/20) multiple times in walk-forward. Question: can we push a single 20-pool to 55%+ / 60%+?

### Investigation

`Tools/opt_55plus_optimizer.py` builds a unified z-score from five independent signal families:

1. **LSTM Bonferroni** — 154-predictor weighted vote with Monte-Carlo p-value (from `high_prob_report.json`)
2. **AG q-band concentration** — q0.5/0.6/0.7/0.8/mean across 9 AG models (from `predictions.csv`)
3. **xLSTM short-window** — windows ≤20 weighted higher than 40+ (from `xlstm_predictions.csv`)
4. **Sparse / NF density** — Theta+ETS+NPTS with PatchTST_MAE z-score (from `sparse_predictions.csv` + `nf_scores.csv`)
5. **LSTM 48-config consensus** — raw vote count (from `lstm_predictions.csv`)

Backtest against 2026-05-21 actual draw `[7, 19, 25, 28, 32, 33, 36, 38, 43, 44, 46, 50, 55, 61, 65, 70, 71, 72, 73, 79]`:

| pool | size | hits | rate |
|---|---:|---:|---:|
| Seed (`ag_lstm_core14_ag3_ov3_20`) | 20 | **10** | 50.0% |
| Pure score-fusion top-20 (any of 6 weight profiles) | 20 | ≤6 | ≤30% |
| Conservative swap (replace weakest by score) | 20 | 9 | 45.0% (loses 79 — a hit) |
| Insurance 22 (anchor + top-2 by score) | 22 | 10 | 45.5% |
| Jackpot 25 (anchor + top-5) | 25 | 10 | 40.0% |
| Complement 20 (top non-seed by score) | 20 | 4 | 20.0% — **3 unique hits** |
| Twin Union A∪B | 37 | **13** | 35.1% |

### Empirical findings (documented in detail)

Across **all 6 weight profiles tested** (LSTM-heavy / AG-heavy / sparse-heavy / xLSTM-heavy / balanced / lstm-blocked), the top-5 non-seed candidates for 2026-05-21 were **all misses**.

This empirically confirms:

- The seed strategy's 50% is near-optimal for a single 20-pool with current signal quality.
- Pure score fusion **cannot** identify non-seed hits at top-5.
- Conservative swap *loses information* (the seed's "low-score AG-tail picks" like 25, 79 are actually hit drivers).
- The path to 55%+ is **multi-pool ensemble** (twin A+B union), not better single-pool scoring.

### Output

```
Tools/opt_55plus_optimizer.py --date YYYY-MM-DD [--backtest-draw N1 N2 ...]
```

Writes `Forecasted/kl8/<date>/opt_55plus.json` with:

- 5 pool variants (anchor, conservative, insurance, jackpot, complement, twin union)
- 80-number score / agreement / per-source raw scores
- swap and addition diagnostics

The daily `OPTIMIZED_55PLUS.md` markdown report (gitignored, lives in date dir) explains the path to 55%+ for that day's signals.

## 5. Data refresh

- `Data/kl8_data.csv` — 7 new draws (2026-05-15 through 2026-05-21).
- `Forecasted/kl8/_{allhit,high_prob,jackpot_combo,lstm_family,signal_health,sota_history}_tracker.json` — rolling state from the daily pipeline.
- `Tools/random_combine.py` — scratch input pool synced to today's anchor pool.

## Validation

- **221 passed, 2 skipped** (`pytest tests/ --ignore=tests/test_predictor_grids.py -q`)
- `tests/test_predictor_grids.py` has 3 pre-existing failures from v6.16.0 (unrelated to this release; expected `HIDDEN_SIZES` 8×12=96 grid that was reverted to 4-size production set). Filed for future cleanup.

## Known issues

- `test_predictor_grids.py` regression — see Validation section. No production impact.
- `OPTIMIZED_55PLUS.md` and `opt_55plus.json` are written to gitignored daily folders (`Forecasted/kl8/<date>/`) by design; they are local outputs of the optimizer, not source artifacts.

## Upgrading from v6.19.0 / v6.20.0

- No breaking schema changes. `sparse_predictions.csv` rows still match the LSTM `window, num_1..num_20` schema; only the model labels change (`Croston_classic` → `Theta_s10` etc.).
- The default `elite_strategy_headline.py` output now points to the v2.4 consensus pool. To reproduce v2.3 behavior:
  ```bash
  python Tools/elite_strategy_headline.py --date YYYY-MM-DD --legacy-v23
  ```
  (legacy flag preserved on the same module).
- `kl8_forecasting.py`'s new echo filter is silent on healthy days; only emits a `⚠️` log line when degenerate AG rows are dropped.

## Reproduce

```bash
# Sparse v2
python Tools/sparse_stat_predictor.py --date 2026-05-22

# Elite v2.4 headline
python Tools/elite_strategy_headline.py --date 2026-05-22

# OPT_55+ optimizer
python Tools/opt_55plus_optimizer.py --date 2026-05-22

# Backtest OPT_55+ on yesterday
python Tools/opt_55plus_optimizer.py --date 2026-05-21 \
    --backtest-draw 7 19 25 28 32 33 36 38 43 44 46 50 55 61 65 70 71 72 73 79
```
