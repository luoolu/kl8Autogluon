# KL8 Sparse Statistical Predictions — 2026-09-08

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2061 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 09 | 17 | 20 | 21 | 27 | 28 | 32 | 37 | 44 | 47 | 51 | 55 | 61 | 63 | 64 | 66 | 68 | 75 |
| **Theta_s20** | 02 | 06 | 14 | 15 | 17 | 20 | 21 | 27 | 28 | 36 | 37 | 44 | 47 | 51 | 55 | 61 | 63 | 64 | 68 | 75 |
| **Theta_s40** | 02 | 14 | 15 | 17 | 20 | 21 | 24 | 27 | 28 | 36 | 37 | 42 | 44 | 47 | 51 | 55 | 61 | 64 | 68 | 75 |
| **ETS_s20** | 02 | 06 | 14 | 15 | 17 | 20 | 21 | 27 | 28 | 36 | 37 | 44 | 47 | 51 | 55 | 61 | 63 | 64 | 68 | 75 |
| **NPTS_s20** | 01 | 02 | 05 | 12 | 13 | 15 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 01 | 02 | 05 | 12 | 13 | 14 | 15 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 21, 27, 28
- **≥5/6 models**: (6 numbers) 02, 15, 21, 27, 28, 63
- **≥4/6 models**: (18 numbers) 02, 14, 15, 17, 20, 21, 27, 28, 37, 44, 47, 51, 55, 61, 63, 64, 68, 75
- **≥3/6 models**: (20 numbers) 02, 06, 14, 15, 17, 20, 21, 27, 28, 36, 37, 44, 47, 51, 55, 61, 63, 64, 68, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 28 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 63 | 5/6 █████ |
| 15 | 5/6 █████ |
| 55 | 4/6 ████ |
| 75 | 4/6 ████ |
| 64 | 4/6 ████ |
| 68 | 4/6 ████ |
| 17 | 4/6 ████ |
| 37 | 4/6 ████ |
| 20 | 4/6 ████ |
| 61 | 4/6 ████ |
| 51 | 4/6 ████ |
| 47 | 4/6 ████ |
| 44 | 4/6 ████ |
| 14 | 4/6 ████ |
| 06 | 3/6 ███ |
| 36 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 56 | 2/6 ██ |
| 41 | 2/6 ██ |
| 34 | 2/6 ██ |
| 73 | 2/6 ██ |
| 50 | 2/6 ██ |
| 46 | 2/6 ██ |
| 05 | 2/6 ██ |
| 01 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
