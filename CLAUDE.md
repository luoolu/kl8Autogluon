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

## Repo layout

| Path | Role |
|------|------|
| `kl8Forecasting/kl8_forecasting.py` | AutoGluon TimeSeries training (vectorized `pd.melt`) |
| `Tools/accuracy_first_engine.py` | Production engine that assembles the daily report |
| `Tools/run_daily.py` | Daily runner: fetch → train → report → health → day-comparison |
| `Tools/*.py` | 63 predictor / pool / SOTA scripts (LSTM, xLSTM, sparse, NF, hybrid, etc.) |
| `tests/` | pytest suite (42 files); run before commits |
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
- **Date handling**: use `issue` (draw number) as time axis, not `date` — there are 11+ market-closed gaps (Spring Festival, National Day). See E95.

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
- `lightning_logs/` and `logs/` grow fast; periodic `rm -rf` is fine but confirm first.
- KL8 long-run return rate is **~57.5%**, not the ~71% previously recorded here (E139 measured it two independent ways from the `extra_*` payout columns in `Data/kl8_data.csv`; all ten "选N" games land in 56.8–58.7%). Any strategy summary implying a higher EV is wrong.

## Memory

Project-specific running context lives in the auto-memory at
`~/.claude/projects/-home-luolu-PycharmProjects-kl8Autogluon/memory/` — index in `MEMORY.md`. This file (CLAUDE.md) holds only stable conventions; ephemeral E## findings stay in memory.
