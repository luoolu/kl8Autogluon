# Latest Time-Series Forecasting Methods Research Plan

## Main Question

Which recent time-series forecasting methods should this KL8 forecasting repo
consider or integrate, given the existing AutoGluon, NeuralForecast, and E112
foundation-model tracks?

## Subtopics

1. Papers with Code latest time-series forecasting entries
   - Identify current method families surfaced by the user-provided task page.
   - Separate benchmark leaderboard claims from methods with usable public code.

2. Foundation models and large time-series models
   - Verify current public releases for TimesFM, Chronos/Chronos2, TiRex,
     Moirai/Moirai-MoE, Time-MoE, Lag-Llama, and related models.
   - Note architecture, licensing/access, and whether the repo already has
     support.

3. Practical KL8 integration path
   - Decide what can be safely added without claiming an edge: daily signal
     ingestion, no-leakage harness support, and report visibility.
   - Preserve the existing honest baseline rule: bootstrap lower bound must
     exceed 0.25 before any method is called predictive.

## Synthesis

Use source-backed findings to update the code only where it is low risk:
deduplicate identical method pools, expose foundation-model outputs in the
all-methods report when present, and document that the current E112 runs did
not beat the KL8 random baseline.
