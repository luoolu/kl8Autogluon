# KL8 Sparse Statistical Predictions — 2026-09-03

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2056 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 14 | 19 | 21 | 36 | 42 | 44 | 50 | 51 | 52 | 53 | 55 | 60 | 61 | 66 | 72 | 73 | 75 | 78 | 79 |
| **Theta_s20** | 03 | 14 | 17 | 19 | 21 | 24 | 28 | 35 | 36 | 41 | 42 | 44 | 50 | 51 | 55 | 60 | 61 | 75 | 78 | 79 |
| **Theta_s40** | 03 | 12 | 14 | 17 | 19 | 21 | 24 | 28 | 33 | 35 | 36 | 41 | 42 | 44 | 47 | 51 | 55 | 60 | 61 | 78 |
| **ETS_s20** | 03 | 14 | 17 | 19 | 21 | 24 | 28 | 35 | 36 | 41 | 42 | 44 | 50 | 51 | 55 | 60 | 61 | 75 | 78 | 79 |
| **NPTS_s20** | 02 | 12 | 13 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 52 | 53 | 56 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 01 | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 14, 21
- **≥5/6 models**: (5 numbers) 14, 21, 28, 41, 50
- **≥4/6 models**: (15 numbers) 03, 14, 19, 21, 28, 36, 41, 42, 44, 50, 51, 55, 60, 61, 78
- **≥3/6 models**: (23 numbers) 03, 12, 14, 17, 19, 21, 24, 28, 35, 36, 41, 42, 44, 50, 51, 53, 55, 60, 61, 73, 75, 78, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 14 | 6/6 ██████ |
| 50 | 5/6 █████ |
| 28 | 5/6 █████ |
| 41 | 5/6 █████ |
| 36 | 4/6 ████ |
| 44 | 4/6 ████ |
| 55 | 4/6 ████ |
| 42 | 4/6 ████ |
| 60 | 4/6 ████ |
| 61 | 4/6 ████ |
| 03 | 4/6 ████ |
| 19 | 4/6 ████ |
| 51 | 4/6 ████ |
| 78 | 4/6 ████ |
| 75 | 3/6 ███ |
| 79 | 3/6 ███ |
| 53 | 3/6 ███ |
| 73 | 3/6 ███ |
| 35 | 3/6 ███ |
| 24 | 3/6 ███ |
| 17 | 3/6 ███ |
| 12 | 3/6 ███ |
| 52 | 2/6 ██ |
| 56 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
