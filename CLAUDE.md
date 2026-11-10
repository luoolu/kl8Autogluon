# kl8Autogluon — Claude Code Project Guide

Lottery time-series prediction stack: AutoGluon TimeSeries + LSTM/xLSTM + NeuralForecast + downstream pool optimizers.

## Quick commands

```bash
# Tests (always use the project venv pytest)
.venv/bin/pytest tests/ -q
.venv/bin/pytest tests/test_accuracy_first_engine.py -q       # single file

# Lint / format
ruff format <path>
ruff check --fix <path>

# Daily pipeline (fetch → train → report → health → comparison)
python Tools/run_daily.py

# Single predictor smoke
python Tools/run_daily.py --skip-fetch --skip-train
```

Python: **3.11.4** (venv at `.venv/`). pytest and ruff are pre-installed.

**AutoGluon 1.6.3+ is required** (1.5.0 → 1.6.1 on 2026-08-09; 1.6.1 → 1.6.3 on 2026-11-08, E154).
1.6.3 was installed with `pip install --no-deps` on the seven `autogluon.*` packages: its dependency bounds are
identical to 1.6.1, including `torch<2.14`, which the venv already exceeds (torch 2.14 works). A plain install would
downgrade torch and break the torchvision pairing. Validation: same 11 models / 108 rows, 107/108 pools identical to 1.6.1.
The stack is now `torch 2.14.0+cu130` + `torchvision 0.29.0+cu130` / `numpy 2.4.2` /
`transformers 5.14` / `gluonts 0.17`. **torchvision must match torch and is not a declared
dependency**: on 2026-09-18 a uv lock/sync (uv.lock rewritten 17:09, torch upgraded 17:12) moved
torch to 2.14 but left torchvision 0.28, so `torchvision::nms` broke the lightning/transformers
imports and AutoGluon silently dropped TFT/DeepAR/Chronos2/Chronos2SmallFineTuned for 7 runs
(19 → 11 `AG_*` model entries) with no failed step. Avoid `uv sync` / `uv run` in this venv.
After any dependency change: reinstall the matching torchvision from the cu130 index, run
`python Tools/check_env_after_upgrade.py`, and confirm `ALL_METHODS_PREDICTIONS.json` still has
21 `AG_*` model entries (11 models + 10 `_qmean`; `SeasonalNaive`'s mean row repeats the last draw and is dropped —
it was 19 while AutoETS/Theta were SeasonalNaive copies, and is 20 on days `RecursiveTabular`'s mean row is dropped too). `statsforecast` is **not** dormant: AutoGluon's `AutoETS` / `DynamicOptimizedTheta` (high_quality preset)
and the E90 sparse Theta/ETS import it. After the numpy 2.4 upgrade (2026-08-09) numba 0.63.1 refused to load, so from
2026-08-10 to 2026-11-06 every `AG_AutoETS_*` / `AG_DynamicOptimizedTheta_*` pool is byte-identical to `AG_SeasonalNaive_*`
(E152; `Tools/fallback_aliases.py` drops them from history). Earlier runs also logged validation-window fallbacks, but
their delivered pools differed from SeasonalNaive. Fixed with `numba==0.64.0` (accepts numpy <2.5, keeps llvmlite 0.46). Training now pre-checks the import and
excludes those models loudly instead of letting them impersonate SeasonalNaive.
1.6 brings `Toto2` into the default `high_quality` model set and adds the
`MQL` / `MAEB` / `WAPEB` / `BIAS` metrics.

**`timesfm[torch]==3.0.1` is required** for the E142 TimesFM 3.0 stream
(`Tools/timesfm3_predictor.py`). It installs into the main `.venv` and pulls no
new transitive deps beyond the existing torch. The weights
`google/timesfm-3.0-pytorch` are under `timesfm-non-commercial-license-v1.0` —
**non-commercial, non-production use only** (the source code stays Apache-2.0).
LoRA adapters cache under the gitignored `timesfm3_models/`; the daily step is
skippable with `run_daily.py --skip-timesfm3` when there is no GPU / no HF access.

**Timestral / PathFM (E154, 2026-11-08)** are installed with `pip install --no-deps` from GitHub
(`mistralai/timestral`, `autogluon/PathFM`); neither moved torch. `Tools/timestral_predictor.py` is a daily
tracking stream (`FM_Timestral_*`, NEGATIVE in replay; skip with `run_daily.py --skip-timestral`). PathFM weights are
CC-BY-NC-4.0 and it is research-only (it echoes the previous draw on 0/1 data). Sources live in `~/ext_src/`.

**Research-only foundation-model packages (E151, 2026-10-10)** also live in the main `.venv`:
`tirex-ts 1.4.2`, `tirex-2 0.3.1` (its `flashrnn 1.0.8` sLSTM kernels were compiled locally with nvcc),
`tinycast 1.0.0` (git) and `nanoforecast 0.2.0`. None of them moved torch/torchvision;
`check_env_after_upgrade.py` reported only the `statsforecast` item (fixed in E152; it now passes). Weights are cached under
`~/.cache/huggingface` (`NX-AI/TiRex-2`, `raws-labs/tinycast`, `eulogik/nanoforecast-500k`). The shell exports
`ALL_PROXY=socks://…`, which `huggingface_hub`'s httpx rejects — run HF downloads with `env -u ALL_PROXY -u all_proxy`
(or `HF_HUB_OFFLINE=1` once cached). Nothing in `Tools/` imports these packages.

## Repo layout

| Path | Role |
|------|------|
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon TimeSeries training (vectorized `pd.melt`) |
| `Tools/accuracy_first_engine.py` | Production engine that assembles the daily report |
| `Tools/run_daily.py` | Daily runner: fetch → train → report → health → day-comparison |
| `Tools/*.py` | ~90 predictor / pool / report scripts (LSTM, xLSTM, sparse, NF, TimesFM 3.0, Timestral, trackers, etc.) |
| `tests/` | pytest suite (~90 files); run before commits |
| `experiments/` | Research artifacts (mostly gitignored); E# series tracked in MEMORY |
| `Forecasted/` | Per-lottery daily snapshots (gitignored under date dirs) |
| `Data/` | Source draw data |
| `dltForecasting/`, `ssqForecasting/` | Sibling lottery pipelines sharing utilities |

## Conventions

- **Do not commit `.claude/`**; it is gitignored. Per-session settings, hooks, and local agent state live there.
- **Do not commit `AutogluonModels/`, `lightning_logs/`, `logs/`, `memory/`** — all gitignored, regenerable.
- **Commit by default.** Any meaningful change (feature, fix, refactor, docs, config, report logic) gets a conventional commit (`feat(kl8): …` / `fix(kl8): …` / `chore(kl8): …`) once tests are green — no need to wait for an explicit ask. Only skip committing for throwaway experiments or unverified work-in-progress.
- **Significant improvements trigger the full release flow.** When a change is a clear win (new SOTA pool promotion, major bug fix, notable metric gain, new predictor family), run the whole series: commit → bump version → push to GitHub → tag → GitHub Release with release notes. See "Release flow" below. PRs only on request.
- **Tests must stay green.** The `tests/` suite is the contract for refactors. Run `.venv/bin/pytest tests/ -q` before declaring work done.
- **Experiments are append-only.** Each E## research push lives under `experiments/` and is summarized in `memory/MEMORY.md` (auto-memory, outside repo). Do not edit prior E## entries; add a new one.
- **Strategy promotion**: a new SOTA pool only replaces an existing one when it Pareto-dominates on `mean`, `P(≥7)`, `P(≥8)`, `P(≥10)` — see E66/E70/E76 entries for the bar.
- **Report text carries no hard-coded results.** Hit rates, p-values and words like 显著 / 已验证 / SOTA must be computed on the day from forward data: score a strategy only on draws after the day it was chosen, test against the exact hypergeometric null (pool of S numbers: mean 0.25·S), and correct for the number of strategies compared. E155 removed ~40 literals from March–May that forward data contradicted.
- **Date handling**: use `issue` (draw number) as time axis, not `date` — there are 11+ market-closed gaps (Spring Festival, National Day). See E95.
- **Use the issue *ordinal*, never the raw issue number, as the AutoGluon timestamp.** Raw issue numbers jump at year boundaries (`2025xxx → 2026001`, up to +936); combined with `freq='ns'` AutoGluon resamples the gap into hundreds of NaN rows (2031 draws → 6210 steps, 67.3% NaN). See E140 and the regression test `test_year_boundary_does_not_inflate_axis_with_nans`.
- **`eval_metric='SQL'` + `eval_metric_seasonal_period=1`** for all order-statistic pipelines. Not WQL (weights position 11 ~2.8× position 1), not MQL (mathematically identical to WQL), and never MAEB/WAPEB (blind to the quantile fan, and they rank the E103 degenerate ladder first). See E140.

## Workflow expectations

1. **Plan before non-trivial changes** — use the planner agent for multi-file work.
2. **TDD when adding predictors / pool strategies** — write a `tests/test_*.py` first.
3. **Run `code-reviewer` after edits** to Tools/ or kl8Forecasting/ before considering work done.
4. **Ruff auto-runs on every Python edit** via `.claude/hooks/ruff_format.sh` (full format + safe fixes).
5. **Commit every meaningful change; release every significant improvement** — see "Release flow" below.

## Release flow

Default policy: **meaningful change → commit; significant improvement → full release**.

1. **Verify** — `.venv/bin/pytest tests/ -q` must be green; never commit with failing tests.
2. **Commit** — conventional message (`feat(kl8): …`, `fix(kl8): …`, `chore(kl8): …`), Chinese summary OK, matching existing history style. Never `git add` model dirs (`AutogluonModels/`, `ag_models*`, `lightning_logs/`, `logs/`, `.claude/`).
3. For a **significant improvement** (SOTA pool promotion per the Pareto bar, major bug fix, notable metric gain, new predictor family, big pipeline capability), additionally:
   a. **Bump version** — update `version` in `pyproject.toml` (minor bump for features, patch for fixes; the semantic `4.x` series is canonical).
   b. **Release notes** — write `RELEASE_NOTES_v<version>.md` (summary, E## experiments covered, commits bundled, metrics) and prepend a matching section to `RELEASE_NOTES.md`; update `CHANGELOG.md`.
   c. **Commit the release** — `feat(kl8): release <version> — <headline>` style, as in history.
   d. **Tag & push** — `git tag v<version>` then `git push origin main --tags` (or `git push origin <branch> --tags`).
   e. **Publish GitHub Release** — `gh release create v<version> --title "v<version> — <headline>" --notes-file RELEASE_NOTES_v<version>.md`.
4. Routine daily-report refreshes stay as plain `chore(kl8): …` commits + push; they do **not** get a version bump or Release.
5. PRs remain on-request only; direct pushes to the default branch are the norm for this repo.

## Common gotchas

- AutoGluon model dirs (`ag_models*`, `AutogluonModels/`) are large; never `git add` them.
- The 0/1 Bernoulli framing collapses intermittent-demand models (Croston/ADIDA/IMAPA) to identical top-20 — see E90. NPTS and NeuralForecast variants give non-degenerate signals.
- NeuralForecast defaults to every GPU (`devices=-1`); on this 2-GPU box that is 2-process DDP,
  which failed with `ncclSystemError` from 2026-09-16. `Tools/neural_forecast_predictor.py` pins `devices=1`.
- Daily `PIPELINE_HEALTH.md` (`Tools/pipeline_health.py`, KL8) compares with the previous 14 *healthy* snapshots:
  a category below 90% of its median or at zero, or a whole model (quantile suffixes grouped) present in the last 7
  healthy snapshots but absent today, logs `[ERROR]` and bannerises `HIGH_HIT_40_45.md`. Alarm days never enter later
  baselines, so an outage stays flagged until fixed. After a deliberate model removal (e.g. an AutoGluon upgrade),
  add the category and date to `BASELINE_RESETS` — otherwise it alarms forever.
- E150 fixed tickets (`experiments/e150_fixed_tickets/FROZEN_TICKETS.json`, every draw from issue 2026259) were pushed
  to GitHub before their first draw. The repo is private, so GitHub's push log is a third-party timestamp, not
  publication. The hash is pinned in `Tools/fixed_tickets.py` (`FROZEN_SHA256`). Never regenerate, re-freeze or edit
  them — `Tools/fixed_ticket_tracker.py` and the tests fail on any change by design.
  The four tickets partition 01–80, so their hits always total 20: the 4-ticket average of 5.0 is an identity, not a result.
- E155 layered pick-10 net (`experiments/e155_ceiling_net/layers_frozen.json`: 8 layers × 8 tickets, issues from 2026300) is
  pinned in `Tools/jackpot_net.py` (`FROZEN_SHA256`) and printed daily in `JACKPOT_NET.md`. Never regenerate or edit it.
  Each layer partitions 01–80, so its eight tickets total 20 hits every draw (identity). Every partition has the same
  jackpot chance (1/1,113,964 per draw for 8 tickets); only the number of layers played changes it, in proportion.
- E156 optimal ten (`experiments/e156_ten_tickets/tickets_frozen.json`: A1–A5, B1–B5 plus C1–C6, issues from 2026300) is
  pinned the same way (`TEN_SHA256` in `Tools/jackpot_net.py`). For 9–16 tickets the best set is **not** a partition plus
  extras: every number sits on one or two tickets and no two tickets share more than one number (waste
  `C(m,2) + 60·(10m − 80)` draws; 1,245 for ten → 1/891,171 per draw). Any ten sensible tickets match it to six digits.
- `lightning_logs/` and `logs/` grow fast; periodic `rm -rf` is fine but confirm first.
- KL8 long-run return rate is **~57.5%**, not the ~71% previously recorded here (E139 measured it two independent ways from the `extra_*` payout columns in `Data/kl8_data.csv`; all ten "选N" games land in 56.8–58.7%). Any strategy summary implying a higher EV is wrong.

## Memory

Project-specific running context lives in the auto-memory at
`~/.claude/projects/-home-luolu-PycharmProjects-kl8Autogluon/memory/` — index in `MEMORY.md`. This file (CLAUDE.md) holds only stable conventions; ephemeral E## findings stay in memory.
