# Release Notes — v6.24.0 (E103 per-number occupancy reframe — order-stat ladder collapse fixed)

**Release date**: 2026-06-01

## Summary

A user observed that the LSTM/xLSTM daily picks were the **same evenly-spaced ladder every day** — `4,7,11,15,…,70,73,77` — which is obviously not a real prediction. This release diagnoses the root cause and reframes both neural predictors so their output finally varies with the data, while being honest that this fixes a *degenerate output*, not hit-rate.

1. **Root cause (E103 diagnosis)**: LSTM/xLSTM did MSE regression on the **20 sorted numbers**. On a signal-free series the MSE-optimal prediction for each sorted position is its mean — the order-statistic ladder `E[k] ≈ k·81/21` — so every config, every day, collapsed to that fixed arithmetic ladder.
2. **Reframe**: both predictors now predict **per-number occupancy** — an 80-dim `sigmoid + BCE` head decoded to top-20 — keeping the existing 20-number CSV contract. New occupancy encode/decode helpers + an `is_order_stat_ladder` degeneracy guard land in `predictor_utils.py`.
3. **Validation**: the ladder is structurally eliminated and config/day variation is restored; hit-rate is unchanged (≈ random) exactly as the i.i.d. diagnosis predicts.

> **Honest scope**: this corrects a degenerate, absurd-looking output — **not** predictive power. KL8 per-number draws remain statistically indistinguishable from i.i.d. Bernoulli(0.25) (E89/E90/E101/E102). The only CI-proven edge is still `AG_Chronos2` (~0.265). Expectation cap unchanged: KL8 long-run return ≈ 71%; every construction here is net-negative EV.

## Commits in this release (v6.23.0..HEAD)

| SHA | Type | Summary |
|---|---|---|
| `bea5267` | feat(predictors) | E103 per-number occupancy reframe — eliminate order-stat ladder collapse |
| `1e660e3` | chore(data) | refresh kl8 tracker snapshots (E103 retrain 2026-06-01) |

## 1. Diagnosis — why every day was the same ladder

Full analysis in `experiments/e103_orderstat_collapse/E103_DIAGNOSIS.md` (read-only, 1962 draws):

- **Each sorted position `k01`–`k20` is near-white-noise around its order-statistic mean.** Empirical means match `E[k]=k·81/21` almost exactly; mean `|lag-1 autocorr|` = **0.022** (≈ 0). Position-wise MSE regression can only learn that mean → output is forever the equidistant ladder.
- **"Inter-position influence" is a sorting artifact, not number dynamics.** Adjacent-position corr = **0.854** is the geometric consequence of the sort constraint (`pos_k` large ⇒ `pos_{k+1}` larger), not a predictable relationship.
- **Per-number occupancy is pure i.i.d. Bernoulli(0.25).** Marginal hit-rate = **0.2500**; first-order `P(drawn | drawn@t-1) = 0.2500` (Δ = −0.0000) → yesterday carries zero information about today.
- **The model contributed ~nothing.** corr(predicted deviation-from-ladder, actual deviation-from-ladder) = **−0.006**; predictions sat at MAD **0.38** from the ladder (real draws ≈ 4–5); day-to-day pool Jaccard = **0.78**.

This simultaneously explains the ladder collapse *and* why no method beats random.

## 2. The reframe — per-number occupancy

`Tools/lstm_predictor.py` + `Tools/xlstm_predictor.py`:
- Target changed from 20 ordered real-valued positions to an **80-dim 0/1 occupancy vector** (`1` if that number is drawn).
- Output head: `sigmoid` per number, **BCE** loss; decode = **top-20 probabilities** → sorted ascending. The 20-number CSV contract (`window,num_1..num_20`) is byte-compatible with every downstream consumer.

`Tools/predictor_utils.py`:
- `encode_occupancy` / `decode_occupancy_topk` helpers.
- **`is_order_stat_ladder`** degeneracy guard — flags any output whose MAD from the ideal ladder is below a threshold, so a future regression back into ladder collapse is caught by tests rather than shipped.

## 3. Validation — 2026-06-01 production retrain

`run_daily.py --date 2026-06-01`, pipeline = 成功, 88 configs retrained:

| Metric | Old (ladder) | LSTM (48 cfg) | xLSTM (40 cfg) |
|---|--:|--:|--:|
| MAD-from-ladder | ~0.4 | **4.68** | **4.86** |
| Jaccard vs ideal ladder | ~1.0 | **0.18** | **0.18** |
| Staples in ≥90% of configs | 20/20 | **5** | **0** |
| Mean config-to-config Jaccard | ~1.0 | 0.44 | 0.19 |

- **Ladder eliminated**: configs now give genuinely different pools (e.g. `h128_w3` → 10,18,32,36,41,61,62; `h256_w12` → 8,20,25,30,46,65,78).
- **Residual LSTM staples (12,27,53,63,71) are honest, not a bug**: they are the all-time marginal-frequency favorites — the Bayes-optimal pick under i.i.d. — and are categorically different from the 20-number arithmetic ladder. xLSTM shows zero such staples.
- **Hit-rate unchanged** (8-day walk-forward ≈ 0.231 ≈ random), exactly as the i.i.d. diagnosis predicts. This release is about output integrity and honesty, not a new edge.
- **Unrelated known failure**: the E91 NeuralForecast preview step exited 1 on an NCCL / `torch.distributed` GPU error — pre-existing, independent of the reframe; the pipeline succeeded overall.

## Validation

- **Full suite: 323 passed, 2 skipped** (`.venv/bin/pytest tests/ -q`), incl. 8 new E103 occupancy tests with a BCE-learns-injected-signal smoke test.
- **Daily run** (`run_daily.py --date 2026-06-01`) green end-to-end; all 88 LSTM/xLSTM configs + downstream reports regenerated from the reframed predictors.
