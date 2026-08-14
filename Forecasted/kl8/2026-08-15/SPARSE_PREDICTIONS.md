# KL8 Sparse Statistical Predictions — 2026-08-15

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2037 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 12 | 13 | 14 | 19 | 21 | 22 | 24 | 25 | 37 | 42 | 45 | 51 | 60 | 61 | 69 | 71 | 72 | 76 | 80 |
| **Theta_s20** | 02 | 10 | 12 | 14 | 18 | 19 | 21 | 22 | 24 | 25 | 32 | 37 | 42 | 44 | 45 | 51 | 60 | 71 | 76 | 80 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 14 | 18 | 19 | 21 | 24 | 27 | 32 | 37 | 42 | 44 | 45 | 51 | 59 | 60 | 71 | 80 |
| **ETS_s20** | 02 | 10 | 12 | 14 | 18 | 19 | 21 | 22 | 24 | 25 | 32 | 37 | 42 | 44 | 45 | 51 | 60 | 71 | 76 | 80 |
| **NPTS_s20** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 39 | 41 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 74 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 39 | 46 | 50 | 53 | 54 | 56 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 12, 14, 21, 71
- **≥5/6 models**: (6 numbers) 02, 12, 14, 21, 32, 71
- **≥4/6 models**: (14 numbers) 02, 12, 14, 19, 21, 24, 32, 37, 42, 45, 51, 60, 71, 80
- **≥3/6 models**: (22 numbers) 02, 10, 12, 14, 18, 19, 21, 22, 24, 25, 27, 32, 37, 42, 44, 45, 51, 60, 69, 71, 76, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 71 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 14 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 32 | 5/6 █████ |
| 45 | 4/6 ████ |
| 80 | 4/6 ████ |
| 24 | 4/6 ████ |
| 51 | 4/6 ████ |
| 37 | 4/6 ████ |
| 60 | 4/6 ████ |
| 42 | 4/6 ████ |
| 19 | 4/6 ████ |
| 22 | 3/6 ███ |
| 25 | 3/6 ███ |
| 76 | 3/6 ███ |
| 69 | 3/6 ███ |
| 18 | 3/6 ███ |
| 44 | 3/6 ███ |
| 10 | 3/6 ███ |
| 27 | 3/6 ███ |
| 56 | 2/6 ██ |
| 46 | 2/6 ██ |
| 05 | 2/6 ██ |
| 28 | 2/6 ██ |
| 63 | 2/6 ██ |
| 50 | 2/6 ██ |
| 39 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
