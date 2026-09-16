# KL8 Sparse Statistical Predictions — 2026-09-17

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2070 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 08 | 09 | 10 | 28 | 29 | 31 | 34 | 39 | 41 | 50 | 53 | 55 | 65 | 66 | 70 | 73 | 74 | 77 | 78 |
| **Theta_s20** | 09 | 15 | 28 | 29 | 31 | 34 | 39 | 41 | 44 | 50 | 51 | 53 | 55 | 63 | 65 | 66 | 73 | 74 | 77 | 78 |
| **Theta_s40** | 03 | 09 | 15 | 21 | 28 | 29 | 34 | 35 | 37 | 41 | 44 | 50 | 51 | 53 | 55 | 61 | 63 | 65 | 73 | 78 |
| **ETS_s20** | 09 | 15 | 28 | 29 | 31 | 34 | 39 | 41 | 44 | 50 | 51 | 53 | 55 | 63 | 65 | 66 | 73 | 74 | 77 | 78 |
| **NPTS_s20** | 02 | 08 | 12 | 13 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 50 | 52 | 56 | 58 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 28, 34, 41, 50, 73
- **≥5/6 models**: (6 numbers) 28, 34, 41, 50, 73, 77
- **≥4/6 models**: (12 numbers) 09, 28, 29, 34, 41, 50, 53, 55, 65, 73, 77, 78
- **≥3/6 models**: (22 numbers) 09, 15, 21, 28, 29, 31, 34, 35, 39, 41, 44, 50, 51, 53, 55, 63, 65, 66, 73, 74, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 34 | 6/6 ██████ |
| 50 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 28 | 6/6 ██████ |
| 77 | 5/6 █████ |
| 53 | 4/6 ████ |
| 29 | 4/6 ████ |
| 65 | 4/6 ████ |
| 55 | 4/6 ████ |
| 09 | 4/6 ████ |
| 78 | 4/6 ████ |
| 39 | 3/6 ███ |
| 74 | 3/6 ███ |
| 31 | 3/6 ███ |
| 66 | 3/6 ███ |
| 63 | 3/6 ███ |
| 44 | 3/6 ███ |
| 51 | 3/6 ███ |
| 15 | 3/6 ███ |
| 21 | 3/6 ███ |
| 35 | 3/6 ███ |
| 05 | 2/6 ██ |
| 08 | 2/6 ██ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 27 | 2/6 ██ |
| 52 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
