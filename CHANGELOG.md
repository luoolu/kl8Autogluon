# Changelog

## [4.10.0] - 2026-04-24

Major upgrade across three experiments (E57 / E58 / E58b) targeting LSTM+xLSTM
prediction quality, reliability, and cross-family analysis. 156 configs × 3-seed
deterministic training replaces the previous 64-config single-seed pipeline.

### E57 — Parameter grid expansion

- `Tools/lstm_predictor.py`: grid **40 → 96 configs**
  - Added `HIDDEN_SIZES` interpolation: `{192, 384, 768}` (E56b identified
    h=256 as the ≥8 sweet spot; interpolate the neighbourhood).
  - Added `WINDOWS` short-tail granularity: `{3, 7, 8, 12}` (50% of historical
    ≥10 hits come from w ≤ 10; neighbourhood around w=5 was unexplored).
- `Tools/xlstm_predictor.py`: grid **24 → 60 configs**
  - Added `EMBEDDING_DIMS = {64, 96}` — LSTM h=64 is the only config with
    2× ≥10 hits; the xLSTM counterpart was missing.
  - Added `WINDOWS = {7, 12, 40, 50}` — alignment with LSTM short-window
    expansion for apples-to-apples family comparison.
  - New CLI flags: `--num-blocks`, `--num-heads`, `--label-suffix` for the
    weekly structural sweep (runbook in LSTM_HIGHHIT_RESEARCH.md §3.3-D).
- New configs do **not** enter the Top-10 selection pool until they have
  n ≥ 15 days of tracker history (gated by `select_top_configs(min_history)`).

### E58 — Training reliability

- New module `Tools/predictor_utils.py` — shared training primitives:
  - `config_seed(label, offset)` — SHA-256 deterministic seed per config
  - `set_seed` — torch / numpy / cuda seeding + `cudnn.deterministic=True`
  - `cosine_warmup_lr` — 3-epoch linear warmup → cosine decay to 10% base_lr
  - `split_train_val` — tail-as-val (time-ordered, no shuffle)
  - `train_with_early_stopping` — patience-10 early stop, restores best-val
  - `ensemble_predict` — average continuous predictions across N seeds
- Both predictors rewritten to share the loop, adopt the same `TrainingConfig`,
  and accept `--num-seeds` (daily=1 / weekly=3).
- LSTM now has gradient clipping 1.0 (was missing; xLSTM already had it).
- Epochs 40 → 60 with early stopping (min 15, patience 10).
- **Byte-identical** outputs on re-run (verified end-to-end).

### E58b — Cross-family deep dive

- New tool `Tools/lstm_xlstm_deep_analysis.py` → produces
  `LSTM_XLSTM_DEEP_ANALYSIS.md` + `lstm_xlstm_deep_analysis.json`:
  - Today's basic stats: `avg_jac`, `peak_vote`, `peak_ratio` per family
  - LSTM family rollup: hidden × window × P(max≥8) / P(max≥10)
  - Top-15 / Bottom-10 LSTM configs ranked by historical ge8_rate
  - **Top-15 intersection / union / frequency** breakdown (new §3.1b)
  - xLSTM per-config stats
  - Cross-family analysis: LSTM ∩ xLSTM top-30, ≥60% / ≥75% / ≥90% consensus
  - Walk-forward backtest of 6 pool-building strategies
  - Plan E2 / F2 / G2 / H / I / J recommendation pools
- Daily report integration (`Tools/run_daily.py`):
  - New step "LSTM 元选择器" → `lstm_meta_selector.py --write`
  - New step "LSTM+xLSTM 深度挖掘" → `lstm_xlstm_deep_analysis.py --write`
  - Summary log now surfaces `HIGH_HIT_CANDIDATES.md`,
    `LSTM_META_SELECTOR.md`, `LSTM_XLSTM_DEEP_ANALYSIS.md`.

### Tests

- **99 → 99 passing** (13 new tests added, existing tests unchanged).
- New file `tests/test_predictor_utils.py` — 10 unit tests covering seed
  determinism, cosine schedule, train/val split, early-stopping loop,
  ensemble averaging.
- New file `tests/test_predictor_grids.py` — 5 smoke tests locking the
  expanded grid constants.
- New file `tests/test_lstm_determinism.py` — 3 end-to-end tests verifying
  same-label → byte-identical 20-number output, different-label divergence,
  3-seed ensemble determinism.
- Extended `tests/test_lstm_meta_selector.py` (+3 tests for E57 labels and
  min_history gating).

### Performance

| Mode | Configs | Seeds | Wall time (A6000) |
|---|---:|---:|---:|
| Legacy (pre-E57) | 64 | 1 | ~5 min |
| E57 daily | 156 | 1 | ~12-18 min |
| E57 + E58 weekly | 156 | 3 | **~50 min** |

### Research findings (today's 2026-04-24 run)

- LSTM `avg_jac` = 0.666 (>> historical cluster-day avg 0.248 / normal 0.235)
- Cross-family ≥90% consensus (5 numbers): `04, 11, 54, 73, 77`
- Top-15 LSTM configs **unanimously agree** on 10 numbers:
  `04, 15, 23, 27, 50, 54, 58, 62, 73, 77` (new Plan J)
- Top-15 union = 30 numbers = Plan G2 (weighted top-30, P(≥8)=59% historical)

### Known caveats

- xLSTM has < 5 days of tracker history; treat as diversity input only until
  n ≥ 15.
- All P(≥8) estimates come from a 22-day walk-forward window; 95% CI ≈ ±15pp.
- KL8 71% payout ceiling applies; strategies optimise **tail variance**
  (jackpot frequency), not expected value.

## [4.9.0] and earlier

See `docs/CODEMAPS/` and memory/ entries (project_e5X_*.md) for per-experiment
history prior to this release.
