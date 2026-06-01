# Release Notes — v6.23.0 (E100 reliability gate + E101 honest headline + E102 optimal picker)

**Release date**: 2026-06-01

## Summary

Five months of walk-forward research converge on one honest conclusion — **KL8 per-number draws are statistically indistinguishable from i.i.d. Bernoulli(0.25)** — and this release rebuilds the daily recommendation around that truth instead of around inflated small-sample point estimates:

1. **E100 — method reliability gate**: a 136-day backfilled backtest ranks every method by bootstrap-CI lower bound, prunes the dead ones, and exposes goal-oriented pools. AutoGluon's long-run hit-rate is ≈ random; the only CI-clear edge is the `AG_Chronos2` cluster (~0.265).
2. **E101 — honest headline**: the daily front page now leads with the LSTM **density family** (best-available, ~0.30 point but CI not proven), demotes the below-random staple consensus (a recommendation-quality bug), and surfaces a de-correlated max-of-3 as the only "more hits" lever.
3. **E102 — optimal picker**: a single authoritative per-objective determination (`OPTIMAL_PICKER.md`) that reads the CI-ranked leaderboard and crowns the proven hit-rate optimum, the best-available short-horizon pool, and the multi-ticket more-hits construction — with brutally honest proven/unproven labels.
4. **Predictor covariates (E98/E99)**: LSTM/xLSTM gain optional per-draw covariate inputs; NeuralForecast gains per-number historical exogenous features.
5. **method_hit_tracker infrastructure** (post-v6.22.0): daily all-methods Top-20 hit ranking, reversal/Sharpe stability, and combo recommendations.

> **Expectation cap**: KL8's long-run return rate is ≈ 71%. Every construction in this stack is net-negative EV — this is entertainment-grade variance shaping, not an investment edge. No strategy summary should imply > 71% EV.

## Commits in this release (v6.22.0..HEAD)

| SHA | Type | Summary |
|---|---|---|
| `b0665b2` | chore(data) | refresh kl8 draws + tracker snapshots through 2026-05-31 |
| `f2571cb` | docs | add CLAUDE.md project guide |
| `61aa3cd` | feat | hyper-consensus, feature-synthesis, honest-headline & optimal-picker tooling |
| `c50d52d` | feat(predictors) | covariate support for LSTM/xLSTM + NF historical-exog |
| `0f9a636` | merge | E100: method reliability gate, multi-ticket optimum, AG clamp, green suite |
| `835643d` | test | align grid tests with committed post-E57 grid + add pytest pythonpath |
| `d934d6f` | fix | clamp AG predictions to [1,80] + surface E100 picks in DAILY_SOTA |
| `888bf19` | feat | E100d multi-ticket max-of-3 — optimal "more hits" construction |
| `58adddd` | feat | E100 method reliability gate + reliability-ranked recommendations |
| `6120960` | fix | pipeline use subprocess for ALL_METHODS + METHOD_STATS generation |
| `3fedf20` | feat | method_hit_tracker — daily combo recommendations |
| `43d5c8c` | fix | method_hit_tracker — add today_recommended_top3 |
| `9a0ba3e` | feat | method_hit_tracker v2 — reversal effect + Sharpe stability |
| `555ebd8` | feat | YESTERDAY_HITS all-methods Top-20 hit ranking |
| `576e727` | feat | add method_hit_tracker — daily hit-rate stats + alerts |
| `1ad28ad` | feat | add daily ALL_METHODS_PREDICTIONS summary generator |

## 1. E100 — Method reliability gate

### Problem
Daily reports surfaced dozens of methods with eye-catching small-sample numbers ("P(≥8)=80%" at n=5) that did not survive on a fair sample. There was no single, sample-size-aware ranking, so attention drifted to noise.

### Fix
`Tools/method_prune.py` + tracker rewrite:
- **136-day backfilled backtest** (127 historical days reconstructed → AutoGluon) ranks every method by **bootstrap 95% CI lower bound**, not point estimate.
- **Dead-method pruning**: methods whose mechanism has collapsed (e.g. degenerate Croston/ADIDA/IMAPA) are dropped.
- **Goal pools**: explicit size-vs-attainability table (size-20 hitting 10–12 is unreachable; large pools never reached 15/30).

### Finding
AutoGluon's long-run hit-rate is ≈ random (34 methods reliably dead); the only directional edge that clears 0.25 on a fair sample is the `AG_Chronos2` quantile cluster at ~0.265. Ensembles, consensus, and hot/cold/overdue all dilute back to random.

## 2. E101 — Honest headline

### Problem
The previous front page led with a raw 7-pool hard-vote **staple consensus** whose day-level walk-forward hit-rate sits *at or below* random (~0.235) — the E80 negative-edge staple problem. Leading with it was a recommendation-quality bug.

### Fix
`Tools/e101_honest_headline.py` (pure scoring/de-correlation/markdown + thin IO):
- **Leads with the density family** (`*_core15_cold5`, `*_core17_cold5_22`) — ~0.30 hit-rate point estimate, the best *available* construction.
- **Reports day-level walk-forward CI** instead of inflated small-n point estimates; the density family's CI_lo dips to ~0.245, so it is explicitly labelled **best-available, not statistically proven**.
- **Demotes the staple consensus** out of the headline.
- **Surfaces de-correlated max-of-3** as the only validated "more hits" lever (mechanical max-over-k, not a per-ticket edge).
- Generates `E101_HONEST_HEADLINE.md`, idempotently prepended to `PRECISION_REPORT.md` + `DAILY_SOTA.md`.

## 3. E102 — Optimal picker + signal-gap closure

### Optimal picker
`Tools/optimal_picker.py` produces the single authoritative `OPTIMAL_PICKER.md`, reading `method_stats.json` (**`top_methods` ∪ `reliable_methods`**) and crowning, per objective:
- **Hit-rate (proven)**: largest-sample method whose CI_lo clears 0.25 — currently only `AG_Chronos2` (~0.265, CI_lo 0.252, n≈139).
- **Best-available short-horizon (unproven)**: highest CI_lo among the n≈10 density pools (~0.30, CI includes random).
- **More-hits (multi-ticket)**: the de-correlated max-of-k construction.

> Integration bug fixed during wiring: `determine()` originally read only `top_methods` (all n≈12 density pools), silently dropping the sole CI-proven picker (`AG_Chronos2` lives in `reliable_methods`). Now merges both lists.

Wired into `run_daily.py` (kl8) **before** the E101 step, so the report stacks as `[E101 honest headline] → [optimal-picker proven-edge banner] → body` — complementary, since the honest headline omits the AG proven edge.

### Signal-gap closure (research, all NEGATIVE)
E102 closed E101's three open critic gaps; none reaches even random 0.25:
- **Hot-streak / Markov-2**: lag-1 P(drawn|drawn@t-1) = 0.2501 ≈ marginal; OOS CI_lo 0.2183.
- **Triples / graph**: best triple {11,38,71} raw lift 1.74× but perm_p 0.43; 0/19600 survive FDR.
- **Set-frame leakage recheck (decisive)**: the earlier 0.273 was n=60 sampling variance, **not leakage** — the embargo=0 control is identical (0.2586), and the score regresses to 0.2589 (CI_lo 0.2446) at n=140.

Multi-ticket more-hits: `AG-vote + NF-PatchTST + core20_cold5_25` (k=3) gives max-of-3 mean 7.50/day vs single-best 6.9 (+0.60), but the CI overlaps the single-best and it **saturates at k=3** — a buy-3 mechanic, not a per-ticket edge.

## 4. Predictor covariates (E98/E99)

- **LSTM/xLSTM** (`Tools/lstm_predictor.py`, `Tools/xlstm_predictor.py`): optional per-draw covariate matrix, StandardScaler-normalized and concatenated to inputs; the clamp-and-round output path is unchanged. xLSTM also gains a `_build_xlstm_config` for structural sweeps (E57).
- **NeuralForecast** (`Tools/neural_forecast_predictor.py`): per-number historical exogenous features (e.g. `last_gap` clipped to 30) via `_build_long_dataframe_with_exog`; NHITS consumes the per-number covariates (E99 Track A).

(Empirically these covariates were validated as **not** a new signal source — see the E98/E99 memory — but the pipeline plumbing ships as a parallel diagnostic.)

## Validation

- **Full suite: 315 passed, 2 skipped** (`.venv/bin/pytest tests/ -q`).
- **Daily run** (`run_daily.py --date 2026-06-01`) green end-to-end; AutoGluon training correctly reused (no new draw data), all reports + `OPTIMAL_PICKER.md` + `E101_HONEST_HEADLINE.md` regenerated.
- The +5 new test files (optimal_picker, honest_headline, e97 ×2, feature_synthesis) include a regression test for the `top_methods ∪ reliable_methods` merge that surfaces the proven AG edge.
