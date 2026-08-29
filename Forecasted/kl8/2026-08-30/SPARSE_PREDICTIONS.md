# KL8 Sparse Statistical Predictions — 2026-08-30

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2052 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 08 | 12 | 17 | 24 | 26 | 28 | 33 | 34 | 35 | 41 | 42 | 44 | 47 | 51 | 59 | 61 | 68 | 74 | 78 |
| **Theta_s20** | 03 | 12 | 13 | 17 | 21 | 24 | 28 | 33 | 34 | 35 | 41 | 42 | 44 | 47 | 51 | 59 | 61 | 68 | 74 | 78 |
| **Theta_s40** | 03 | 07 | 10 | 12 | 17 | 20 | 21 | 24 | 28 | 33 | 35 | 41 | 42 | 44 | 45 | 47 | 51 | 59 | 61 | 78 |
| **ETS_s20** | 03 | 12 | 13 | 17 | 21 | 24 | 28 | 33 | 34 | 35 | 41 | 42 | 44 | 47 | 51 | 59 | 61 | 68 | 74 | 78 |
| **NPTS_s20** | 01 | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 64 | 71 | 73 | 77 |
| **NPTS_s40** | 01 | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 28, 35, 41
- **≥5/6 models**: (6 numbers) 12, 21, 28, 34, 35, 41
- **≥4/6 models**: (17 numbers) 03, 12, 17, 21, 24, 28, 33, 34, 35, 41, 42, 44, 47, 51, 59, 61, 78
- **≥3/6 models**: (20 numbers) 03, 07, 12, 17, 21, 24, 28, 33, 34, 35, 41, 42, 44, 47, 51, 59, 61, 68, 74, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 28 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 34 | 5/6 █████ |
| 21 | 5/6 █████ |
| 59 | 4/6 ████ |
| 44 | 4/6 ████ |
| 47 | 4/6 ████ |
| 51 | 4/6 ████ |
| 33 | 4/6 ████ |
| 61 | 4/6 ████ |
| 17 | 4/6 ████ |
| 42 | 4/6 ████ |
| 24 | 4/6 ████ |
| 78 | 4/6 ████ |
| 03 | 4/6 ████ |
| 74 | 3/6 ███ |
| 68 | 3/6 ███ |
| 07 | 3/6 ███ |
| 13 | 2/6 ██ |
| 56 | 2/6 ██ |
| 02 | 2/6 ██ |
| 73 | 2/6 ██ |
| 27 | 2/6 ██ |
| 05 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 50 | 2/6 ██ |
| 01 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
