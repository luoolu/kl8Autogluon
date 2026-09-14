# KL8 Sparse Statistical Predictions — 2026-09-15

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2068 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 07 | 09 | 18 | 28 | 29 | 31 | 39 | 43 | 44 | 53 | 54 | 55 | 56 | 58 | 61 | 63 | 65 | 71 | 73 |
| **Theta_s20** | 09 | 20 | 21 | 28 | 29 | 31 | 36 | 37 | 39 | 43 | 44 | 53 | 55 | 56 | 61 | 63 | 65 | 68 | 73 | 75 |
| **Theta_s40** | 03 | 09 | 15 | 18 | 20 | 21 | 28 | 29 | 36 | 37 | 44 | 51 | 53 | 55 | 56 | 61 | 63 | 65 | 68 | 75 |
| **ETS_s20** | 09 | 20 | 21 | 28 | 29 | 31 | 36 | 37 | 39 | 43 | 44 | 53 | 55 | 56 | 61 | 63 | 65 | 68 | 73 | 75 |
| **NPTS_s20** | 02 | 05 | 08 | 09 | 11 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 35 | 50 | 52 | 56 | 58 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 56
- **≥5/6 models**: (6 numbers) 09, 21, 28, 56, 63, 73
- **≥4/6 models**: (12 numbers) 09, 21, 28, 29, 44, 53, 55, 56, 61, 63, 65, 73
- **≥3/6 models**: (22 numbers) 05, 09, 20, 21, 28, 29, 31, 36, 37, 39, 43, 44, 53, 55, 56, 61, 63, 65, 68, 71, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 56 | 6/6 ██████ |
| 63 | 5/6 █████ |
| 73 | 5/6 █████ |
| 09 | 5/6 █████ |
| 28 | 5/6 █████ |
| 21 | 5/6 █████ |
| 55 | 4/6 ████ |
| 29 | 4/6 ████ |
| 65 | 4/6 ████ |
| 44 | 4/6 ████ |
| 53 | 4/6 ████ |
| 61 | 4/6 ████ |
| 39 | 3/6 ███ |
| 43 | 3/6 ███ |
| 31 | 3/6 ███ |
| 71 | 3/6 ███ |
| 05 | 3/6 ███ |
| 37 | 3/6 ███ |
| 36 | 3/6 ███ |
| 20 | 3/6 ███ |
| 68 | 3/6 ███ |
| 75 | 3/6 ███ |
| 58 | 2/6 ██ |
| 18 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 52 | 2/6 ██ |
| 34 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
