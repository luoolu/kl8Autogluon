# KL8 Sparse Statistical Predictions — 2026-09-01

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2054 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 07 | 14 | 17 | 24 | 26 | 28 | 34 | 35 | 36 | 41 | 42 | 44 | 52 | 55 | 59 | 61 | 63 | 65 |
| **Theta_s20** | 03 | 05 | 07 | 14 | 17 | 24 | 28 | 33 | 34 | 35 | 36 | 41 | 42 | 44 | 47 | 51 | 55 | 59 | 61 | 67 |
| **Theta_s40** | 03 | 05 | 07 | 12 | 14 | 17 | 19 | 21 | 24 | 28 | 33 | 35 | 36 | 41 | 42 | 44 | 47 | 51 | 61 | 67 |
| **ETS_s20** | 03 | 05 | 07 | 14 | 17 | 24 | 28 | 33 | 34 | 35 | 36 | 41 | 42 | 44 | 47 | 51 | 55 | 59 | 61 | 67 |
| **NPTS_s20** | 01 | 02 | 05 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 01 | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 05, 14, 28, 41
- **≥5/6 models**: (7 numbers) 05, 07, 14, 28, 34, 35, 41
- **≥4/6 models**: (14 numbers) 03, 05, 07, 14, 17, 24, 28, 34, 35, 36, 41, 42, 44, 61
- **≥3/6 models**: (23 numbers) 03, 05, 07, 12, 14, 17, 21, 24, 28, 33, 34, 35, 36, 41, 42, 44, 47, 51, 55, 59, 61, 63, 67


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 28 | 6/6 ██████ |
| 05 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 14 | 6/6 ██████ |
| 35 | 5/6 █████ |
| 34 | 5/6 █████ |
| 07 | 5/6 █████ |
| 44 | 4/6 ████ |
| 17 | 4/6 ████ |
| 42 | 4/6 ████ |
| 36 | 4/6 ████ |
| 61 | 4/6 ████ |
| 24 | 4/6 ████ |
| 03 | 4/6 ████ |
| 55 | 3/6 ███ |
| 63 | 3/6 ███ |
| 59 | 3/6 ███ |
| 47 | 3/6 ███ |
| 51 | 3/6 ███ |
| 33 | 3/6 ███ |
| 67 | 3/6 ███ |
| 12 | 3/6 ███ |
| 21 | 3/6 ███ |
| 27 | 2/6 ██ |
| 73 | 2/6 ██ |
| 56 | 2/6 ██ |
| 46 | 2/6 ██ |
| 02 | 2/6 ██ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
