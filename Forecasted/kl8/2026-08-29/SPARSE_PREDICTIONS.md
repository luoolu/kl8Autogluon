# KL8 Sparse Statistical Predictions — 2026-08-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2051 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 08 | 13 | 14 | 21 | 24 | 28 | 33 | 35 | 38 | 41 | 44 | 47 | 48 | 51 | 56 | 59 | 77 | 78 | 80 |
| **Theta_s20** | 03 | 07 | 08 | 13 | 15 | 20 | 21 | 24 | 28 | 33 | 35 | 41 | 45 | 47 | 48 | 51 | 59 | 67 | 78 | 80 |
| **Theta_s40** | 03 | 07 | 10 | 12 | 17 | 18 | 20 | 21 | 24 | 28 | 33 | 35 | 41 | 42 | 45 | 47 | 51 | 67 | 78 | 80 |
| **ETS_s20** | 03 | 07 | 08 | 13 | 15 | 20 | 21 | 24 | 28 | 33 | 35 | 41 | 45 | 47 | 48 | 51 | 59 | 67 | 78 | 80 |
| **NPTS_s20** | 01 | 02 | 05 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 64 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 56 | 63 | 64 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 21, 28, 35, 41
- **≥5/6 models**: (4 numbers) 21, 28, 35, 41
- **≥4/6 models**: (12 numbers) 03, 07, 21, 24, 28, 33, 35, 41, 47, 51, 78, 80
- **≥3/6 models**: (22 numbers) 03, 07, 08, 12, 13, 14, 20, 21, 24, 28, 33, 35, 41, 45, 47, 48, 51, 56, 59, 67, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 28 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 47 | 4/6 ████ |
| 33 | 4/6 ████ |
| 24 | 4/6 ████ |
| 78 | 4/6 ████ |
| 03 | 4/6 ████ |
| 51 | 4/6 ████ |
| 80 | 4/6 ████ |
| 07 | 4/6 ████ |
| 08 | 3/6 ███ |
| 13 | 3/6 ███ |
| 59 | 3/6 ███ |
| 48 | 3/6 ███ |
| 14 | 3/6 ███ |
| 56 | 3/6 ███ |
| 67 | 3/6 ███ |
| 20 | 3/6 ███ |
| 45 | 3/6 ███ |
| 12 | 3/6 ███ |
| 77 | 2/6 ██ |
| 15 | 2/6 ██ |
| 02 | 2/6 ██ |
| 05 | 2/6 ██ |
| 73 | 2/6 ██ |
| 27 | 2/6 ██ |
| 46 | 2/6 ██ |
| 50 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
