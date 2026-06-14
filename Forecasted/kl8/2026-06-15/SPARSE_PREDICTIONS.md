# KL8 Sparse Statistical Predictions — 2026-06-15

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1976 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 10 | 12 | 17 | 18 | 24 | 27 | 30 | 37 | 38 | 44 | 47 | 49 | 54 | 59 | 62 | 71 | 72 | 77 | 78 |
| **Theta_s20** | 07 | 10 | 11 | 12 | 17 | 18 | 24 | 27 | 30 | 37 | 38 | 47 | 49 | 50 | 54 | 59 | 66 | 72 | 77 | 78 |
| **Theta_s40** | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 24 | 27 | 30 | 33 | 37 | 38 | 50 | 53 | 54 | 59 | 66 | 75 | 77 |
| **ETS_s20** | 07 | 10 | 11 | 12 | 17 | 18 | 24 | 27 | 30 | 37 | 38 | 47 | 49 | 50 | 54 | 59 | 66 | 72 | 77 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 41 | 45 | 53 | 54 | 57 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 07, 10, 27
- **≥5/6 models**: (5 numbers) 07, 10, 11, 27, 54
- **≥4/6 models**: (14 numbers) 07, 10, 11, 12, 17, 18, 24, 27, 30, 37, 38, 54, 59, 77
- **≥3/6 models**: (23 numbers) 07, 10, 11, 12, 17, 18, 24, 27, 30, 33, 37, 38, 47, 49, 50, 53, 54, 59, 66, 71, 72, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 07 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 54 | 5/6 █████ |
| 11 | 5/6 █████ |
| 12 | 4/6 ████ |
| 17 | 4/6 ████ |
| 18 | 4/6 ████ |
| 59 | 4/6 ████ |
| 77 | 4/6 ████ |
| 24 | 4/6 ████ |
| 37 | 4/6 ████ |
| 38 | 4/6 ████ |
| 30 | 4/6 ████ |
| 49 | 3/6 ███ |
| 72 | 3/6 ███ |
| 71 | 3/6 ███ |
| 47 | 3/6 ███ |
| 78 | 3/6 ███ |
| 66 | 3/6 ███ |
| 50 | 3/6 ███ |
| 53 | 3/6 ███ |
| 33 | 3/6 ███ |
| 02 | 2/6 ██ |
| 35 | 2/6 ██ |
| 57 | 2/6 ██ |
| 01 | 2/6 ██ |
| 80 | 2/6 ██ |
| 20 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
