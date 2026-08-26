# KL8 Sparse Statistical Predictions — 2026-08-27

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2049 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 08 | 10 | 13 | 15 | 17 | 19 | 20 | 22 | 24 | 27 | 28 | 35 | 41 | 42 | 45 | 46 | 47 | 48 | 67 |
| **Theta_s20** | 03 | 10 | 12 | 15 | 17 | 18 | 19 | 20 | 21 | 22 | 24 | 28 | 35 | 41 | 42 | 45 | 46 | 47 | 51 | 67 |
| **Theta_s40** | 02 | 03 | 10 | 12 | 15 | 17 | 18 | 19 | 20 | 21 | 24 | 28 | 33 | 35 | 41 | 42 | 45 | 47 | 51 | 67 |
| **ETS_s20** | 03 | 10 | 12 | 15 | 17 | 18 | 19 | 20 | 21 | 22 | 24 | 28 | 35 | 41 | 42 | 45 | 46 | 47 | 51 | 67 |
| **NPTS_s20** | 02 | 05 | 12 | 14 | 15 | 16 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 53 | 56 | 63 | 64 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 15, 28, 35, 41
- **≥5/6 models**: (7 numbers) 12, 15, 21, 28, 35, 41, 46
- **≥4/6 models**: (17 numbers) 03, 10, 12, 15, 17, 19, 20, 21, 24, 28, 35, 41, 42, 45, 46, 47, 67
- **≥3/6 models**: (22 numbers) 02, 03, 10, 12, 15, 17, 18, 19, 20, 21, 22, 24, 27, 28, 35, 41, 42, 45, 46, 47, 51, 67


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 28 | 6/6 ██████ |
| 15 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 46 | 5/6 █████ |
| 21 | 5/6 █████ |
| 12 | 5/6 █████ |
| 47 | 4/6 ████ |
| 67 | 4/6 ████ |
| 17 | 4/6 ████ |
| 42 | 4/6 ████ |
| 45 | 4/6 ████ |
| 20 | 4/6 ████ |
| 10 | 4/6 ████ |
| 19 | 4/6 ████ |
| 24 | 4/6 ████ |
| 03 | 4/6 ████ |
| 22 | 3/6 ███ |
| 27 | 3/6 ███ |
| 18 | 3/6 ███ |
| 51 | 3/6 ███ |
| 02 | 3/6 ███ |
| 56 | 2/6 ██ |
| 05 | 2/6 ██ |
| 50 | 2/6 ██ |
| 14 | 2/6 ██ |
| 73 | 2/6 ██ |
| 63 | 2/6 ██ |
| 34 | 2/6 ██ |
| 48 | 1/6 █ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
