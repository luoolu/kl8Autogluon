# KL8 Sparse Statistical Predictions — 2026-08-14

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2036 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 08 | 12 | 14 | 18 | 21 | 23 | 24 | 36 | 37 | 44 | 45 | 47 | 51 | 55 | 60 | 61 | 71 | 78 | 80 |
| **Theta_s20** | 04 | 07 | 10 | 12 | 14 | 18 | 21 | 24 | 32 | 37 | 42 | 44 | 45 | 47 | 51 | 60 | 61 | 71 | 78 | 80 |
| **Theta_s40** | 02 | 04 | 07 | 10 | 12 | 14 | 18 | 21 | 24 | 27 | 32 | 35 | 37 | 42 | 44 | 45 | 51 | 59 | 60 | 71 |
| **ETS_s20** | 04 | 07 | 10 | 12 | 14 | 18 | 21 | 24 | 32 | 37 | 42 | 44 | 45 | 47 | 51 | 60 | 61 | 71 | 78 | 80 |
| **NPTS_s20** | 02 | 05 | 07 | 12 | 15 | 21 | 27 | 28 | 32 | 34 | 39 | 45 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 74 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 39 | 46 | 50 | 54 | 56 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 07, 12, 21, 71
- **≥5/6 models**: (7 numbers) 07, 12, 14, 21, 32, 45, 71
- **≥4/6 models**: (13 numbers) 07, 12, 14, 18, 21, 24, 32, 37, 44, 45, 51, 60, 71
- **≥3/6 models**: (22 numbers) 02, 04, 07, 10, 12, 14, 18, 21, 24, 27, 32, 37, 42, 44, 45, 47, 51, 60, 61, 71, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 71 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 07 | 6/6 ██████ |
| 14 | 5/6 █████ |
| 45 | 5/6 █████ |
| 32 | 5/6 █████ |
| 51 | 4/6 ████ |
| 37 | 4/6 ████ |
| 60 | 4/6 ████ |
| 24 | 4/6 ████ |
| 18 | 4/6 ████ |
| 44 | 4/6 ████ |
| 61 | 3/6 ███ |
| 80 | 3/6 ███ |
| 78 | 3/6 ███ |
| 47 | 3/6 ███ |
| 10 | 3/6 ███ |
| 42 | 3/6 ███ |
| 04 | 3/6 ███ |
| 02 | 3/6 ███ |
| 27 | 3/6 ███ |
| 46 | 2/6 ██ |
| 56 | 2/6 ██ |
| 50 | 2/6 ██ |
| 63 | 2/6 ██ |
| 05 | 2/6 ██ |
| 28 | 2/6 ██ |
| 74 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
