# KL8 Sparse Statistical Predictions — 2026-08-17

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2039 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 07 | 08 | 11 | 14 | 18 | 19 | 21 | 22 | 24 | 28 | 29 | 41 | 43 | 45 | 47 | 49 | 76 | 78 | 80 |
| **Theta_s20** | 07 | 10 | 11 | 12 | 14 | 18 | 19 | 21 | 22 | 24 | 29 | 37 | 42 | 45 | 47 | 51 | 71 | 76 | 78 | 80 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 14 | 18 | 19 | 21 | 24 | 29 | 32 | 37 | 42 | 45 | 51 | 59 | 71 | 78 | 80 |
| **ETS_s20** | 07 | 10 | 11 | 12 | 14 | 18 | 19 | 21 | 22 | 24 | 29 | 37 | 42 | 45 | 47 | 51 | 71 | 76 | 78 | 80 |
| **NPTS_s20** | 02 | 05 | 12 | 13 | 14 | 15 | 21 | 27 | 28 | 32 | 39 | 46 | 50 | 53 | 56 | 61 | 63 | 64 | 69 | 71 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 39 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 14, 21
- **≥5/6 models**: (5 numbers) 07, 12, 14, 21, 71
- **≥4/6 models**: (13 numbers) 07, 11, 12, 14, 18, 19, 21, 24, 29, 45, 71, 78, 80
- **≥3/6 models**: (23 numbers) 02, 07, 10, 11, 12, 14, 18, 19, 21, 22, 24, 28, 29, 32, 37, 42, 45, 47, 51, 71, 76, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 14 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 12 | 5/6 █████ |
| 71 | 5/6 █████ |
| 24 | 4/6 ████ |
| 80 | 4/6 ████ |
| 18 | 4/6 ████ |
| 78 | 4/6 ████ |
| 29 | 4/6 ████ |
| 11 | 4/6 ████ |
| 19 | 4/6 ████ |
| 45 | 4/6 ████ |
| 22 | 3/6 ███ |
| 76 | 3/6 ███ |
| 47 | 3/6 ███ |
| 28 | 3/6 ███ |
| 51 | 3/6 ███ |
| 37 | 3/6 ███ |
| 10 | 3/6 ███ |
| 42 | 3/6 ███ |
| 02 | 3/6 ███ |
| 32 | 3/6 ███ |
| 56 | 2/6 ██ |
| 46 | 2/6 ██ |
| 27 | 2/6 ██ |
| 50 | 2/6 ██ |
| 39 | 2/6 ██ |
| 05 | 2/6 ██ |
| 63 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
