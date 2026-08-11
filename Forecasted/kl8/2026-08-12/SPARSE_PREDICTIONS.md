# KL8 Sparse Statistical Predictions — 2026-08-12

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2034 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 07 | 08 | 10 | 11 | 12 | 14 | 21 | 37 | 42 | 45 | 51 | 56 | 58 | 60 | 66 | 71 | 74 | 77 | 80 |
| **Theta_s20** | 04 | 08 | 10 | 11 | 12 | 14 | 18 | 21 | 32 | 37 | 42 | 45 | 51 | 53 | 56 | 58 | 60 | 71 | 74 | 77 |
| **Theta_s40** | 02 | 04 | 10 | 11 | 12 | 14 | 18 | 27 | 32 | 37 | 42 | 44 | 45 | 51 | 53 | 56 | 60 | 71 | 74 | 77 |
| **ETS_s20** | 04 | 08 | 10 | 11 | 12 | 14 | 18 | 21 | 32 | 37 | 42 | 45 | 51 | 53 | 56 | 58 | 60 | 71 | 74 | 77 |
| **NPTS_s20** | 02 | 05 | 07 | 08 | 12 | 14 | 27 | 28 | 32 | 35 | 39 | 45 | 46 | 48 | 50 | 54 | 56 | 63 | 69 | 71 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 27 | 28 | 32 | 34 | 35 | 39 | 46 | 50 | 54 | 56 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 14, 56, 71
- **≥5/6 models**: (7 numbers) 12, 14, 32, 45, 56, 71, 74
- **≥4/6 models**: (16 numbers) 04, 08, 10, 11, 12, 14, 32, 37, 42, 45, 51, 56, 60, 71, 74, 77
- **≥3/6 models**: (23 numbers) 02, 04, 07, 08, 10, 11, 12, 14, 18, 21, 27, 32, 37, 42, 45, 51, 53, 56, 58, 60, 71, 74, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 14 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 45 | 5/6 █████ |
| 74 | 5/6 █████ |
| 32 | 5/6 █████ |
| 37 | 4/6 ████ |
| 60 | 4/6 ████ |
| 08 | 4/6 ████ |
| 42 | 4/6 ████ |
| 10 | 4/6 ████ |
| 77 | 4/6 ████ |
| 04 | 4/6 ████ |
| 51 | 4/6 ████ |
| 11 | 4/6 ████ |
| 58 | 3/6 ███ |
| 21 | 3/6 ███ |
| 07 | 3/6 ███ |
| 18 | 3/6 ███ |
| 53 | 3/6 ███ |
| 02 | 3/6 ███ |
| 27 | 3/6 ███ |
| 46 | 2/6 ██ |
| 50 | 2/6 ██ |
| 69 | 2/6 ██ |
| 63 | 2/6 ██ |
| 05 | 2/6 ██ |
| 54 | 2/6 ██ |
| 39 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
