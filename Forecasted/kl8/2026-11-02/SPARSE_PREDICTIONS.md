# KL8 Sparse Statistical Predictions — 2026-11-02

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2112 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 09 | 16 | 19 | 24 | 25 | 27 | 34 | 40 | 47 | 50 | 56 | 58 | 59 | 61 | 66 | 73 | 75 | 78 |
| **Theta_s20** | 03 | 05 | 09 | 16 | 19 | 24 | 27 | 34 | 40 | 47 | 50 | 52 | 56 | 58 | 61 | 66 | 72 | 73 | 75 | 78 |
| **Theta_s40** | 03 | 07 | 09 | 11 | 16 | 24 | 27 | 40 | 44 | 47 | 50 | 52 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 78 |
| **ETS_s20** | 03 | 05 | 09 | 16 | 19 | 24 | 27 | 34 | 40 | 47 | 50 | 52 | 56 | 58 | 61 | 66 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 12 | 13 | 18 | 21 | 25 | 27 | 29 | 41 | 46 | 53 | 56 | 57 | 58 | 59 | 63 | 66 | 69 | 73 | 74 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 25 | 26 | 27 | 41 | 46 | 53 | 56 | 58 | 59 | 63 | 66 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 27, 56, 58, 66, 73
- **≥5/6 models**: (6 numbers) 09, 27, 56, 58, 66, 73
- **≥4/6 models**: (14 numbers) 03, 09, 16, 24, 27, 40, 47, 50, 56, 58, 61, 66, 73, 78
- **≥3/6 models**: (22 numbers) 03, 05, 09, 16, 19, 24, 25, 27, 34, 40, 47, 50, 52, 56, 58, 59, 61, 66, 72, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 58 | 6/6 ██████ |
| 66 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 09 | 5/6 █████ |
| 03 | 4/6 ████ |
| 40 | 4/6 ████ |
| 16 | 4/6 ████ |
| 24 | 4/6 ████ |
| 78 | 4/6 ████ |
| 61 | 4/6 ████ |
| 50 | 4/6 ████ |
| 47 | 4/6 ████ |
| 34 | 3/6 ███ |
| 05 | 3/6 ███ |
| 19 | 3/6 ███ |
| 25 | 3/6 ███ |
| 59 | 3/6 ███ |
| 75 | 3/6 ███ |
| 72 | 3/6 ███ |
| 52 | 3/6 ███ |
| 12 | 2/6 ██ |
| 41 | 2/6 ██ |
| 46 | 2/6 ██ |
| 02 | 2/6 ██ |
| 53 | 2/6 ██ |
| 69 | 2/6 ██ |
| 74 | 2/6 ██ |
| 63 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
