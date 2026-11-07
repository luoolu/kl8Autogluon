# KL8 Sparse Statistical Predictions — 2026-11-08

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2118 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 07 | 11 | 13 | 16 | 19 | 25 | 34 | 36 | 42 | 43 | 44 | 45 | 48 | 50 | 58 | 72 | 73 | 75 |
| **Theta_s20** | 02 | 05 | 07 | 11 | 16 | 19 | 25 | 34 | 36 | 42 | 43 | 44 | 45 | 48 | 50 | 56 | 58 | 72 | 73 | 75 |
| **Theta_s40** | 02 | 05 | 07 | 09 | 11 | 16 | 25 | 34 | 43 | 44 | 45 | 50 | 52 | 56 | 58 | 66 | 68 | 72 | 73 | 75 |
| **ETS_s20** | 02 | 05 | 07 | 11 | 16 | 19 | 25 | 34 | 36 | 42 | 43 | 44 | 45 | 48 | 50 | 56 | 58 | 72 | 73 | 75 |
| **NPTS_s20** | 01 | 02 | 07 | 11 | 12 | 18 | 21 | 25 | 27 | 41 | 46 | 53 | 57 | 59 | 61 | 63 | 72 | 73 | 74 | 80 |
| **NPTS_s40** | 02 | 07 | 09 | 11 | 12 | 13 | 18 | 21 | 27 | 41 | 46 | 53 | 56 | 57 | 59 | 63 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 07, 11, 73
- **≥5/6 models**: (6 numbers) 02, 07, 11, 25, 72, 73
- **≥4/6 models**: (16 numbers) 02, 05, 07, 11, 16, 25, 34, 43, 44, 45, 50, 56, 58, 72, 73, 75
- **≥3/6 models**: (20 numbers) 02, 05, 07, 11, 16, 19, 25, 34, 36, 42, 43, 44, 45, 48, 50, 56, 58, 72, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 07 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 25 | 5/6 █████ |
| 72 | 5/6 █████ |
| 45 | 4/6 ████ |
| 50 | 4/6 ████ |
| 43 | 4/6 ████ |
| 05 | 4/6 ████ |
| 58 | 4/6 ████ |
| 44 | 4/6 ████ |
| 75 | 4/6 ████ |
| 16 | 4/6 ████ |
| 34 | 4/6 ████ |
| 56 | 4/6 ████ |
| 42 | 3/6 ███ |
| 36 | 3/6 ███ |
| 48 | 3/6 ███ |
| 19 | 3/6 ███ |
| 13 | 2/6 ██ |
| 09 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 21 | 2/6 ██ |
| 41 | 2/6 ██ |
| 80 | 2/6 ██ |
| 18 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
