# Latest Time-Series Foundation Methods Findings

Research date: 2026-06-13

## Sources Reviewed

- User-provided Papers with Code task page:
  https://paperswithcode.co/tasks/time-series-forecasting?order_by=date_published
- TimesFM repo:
  https://github.com/google-research/timesfm
- Chronos forecasting repo:
  https://github.com/amazon-science/chronos-forecasting
- Chronos-2 paper:
  https://arxiv.org/abs/2510.15821
- TiRex repo:
  https://github.com/NX-AI/tirex
- Uni2TS / Moirai repo:
  https://github.com/SalesforceAIResearch/uni2ts
- Moirai 2.0 model card:
  https://huggingface.co/Salesforce/moirai-2.0-R-small
- Time-MoE repo:
  https://github.com/Time-MoE/Time-MoE

## Method Families That Matter Now

1. Chronos-2
   - Released in the Chronos repo as the latest Chronos family member.
   - Supports univariate, multivariate, and covariate-informed zero-shot
     forecasting.
   - Practical status in this repo: already appears in AutoGluon output as
     `AG_Chronos2_*`, so it is already part of daily predictions.

2. TimesFM 2.5
   - Google repo identifies 2.5 as the latest model version.
   - Key changes vs 2.0: 200M parameters, context up to 16k, continuous quantile
     forecast head, and XReg covariate support.
   - Practical status in this repo: covered by E112 zero-shot adapter and
     no-leakage walk-forward results.

3. TiRex
   - NX-AI describes TiRex as a 35M-parameter xLSTM-based pretrained time-series
     model with point and quantile outputs.
   - Practical status in this repo: covered by E112 zero-shot adapter and
     no-leakage walk-forward results.

4. Moirai-MoE and Moirai 2.0
   - Uni2TS released Moirai-MoE weights in 2024 and Moirai-2.0-R-small in 2025.
   - Moirai 2.0 uses decoder-only universal forecasting with quantile loss and
     multi-token prediction.
   - Practical status in this repo: Moirai-MoE is covered by E112; Moirai 2.0 is
     a next adapter candidate but its Hugging Face model card is CC-BY-NC-4.0,
     so deployment use needs care.

5. Time-MoE
   - ICLR 2025 Spotlight; MoE decoder-only foundation family, up to 2.4B
     parameters, context + horizon limit around 4096 in the public README.
   - Practical status in this repo: not yet run locally. Added a generic
     `foundation_predictions.csv` ingestion path so Time-MoE daily outputs can
     enter the unified report without restructuring the pipeline.

## KL8-Specific Conclusion

The repo already ran E112 no-leakage tests for TimesFM 2.5, TiRex, and
Moirai-MoE. None beat the KL8 0.25 random baseline by the pre-registered rule
CI lower bound > 0.25. Therefore the correct production stance is:

- keep latest foundation methods visible as experimental signals;
- do not promote them as predictive edge until no-leakage backtests clear the
  same baseline rule;
- prevent exact duplicate pools such as q0.5/qmean from counting as independent
  methods in trend, complementary-pair, and co-hit reports.

## Code Actions Taken

- Added duplicate-pool diagnostics to `ALL_METHODS_PREDICTIONS`.
- Added `FoundationTS` ingestion via `foundation_predictions.csv`.
- Added `foundation_predictions.csv` to daily SOTA cross-source synthesis.
- Collapsed exact duplicate pools in E110/E111 trend analytics and preserved
  method suffixes when shortening long labels.
