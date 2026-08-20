# KL8 Sparse Statistical Predictions — 2026-08-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2043 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 05 | 07 | 10 | 17 | 18 | 20 | 21 | 24 | 25 | 28 | 33 | 34 | 35 | 38 | 41 | 51 | 58 | 80 |
| **Theta_s20** | 02 | 03 | 05 | 07 | 10 | 12 | 17 | 18 | 20 | 21 | 24 | 25 | 28 | 33 | 35 | 41 | 51 | 58 | 71 | 80 |
| **Theta_s40** | 02 | 03 | 05 | 07 | 10 | 12 | 17 | 18 | 21 | 24 | 25 | 28 | 32 | 33 | 35 | 37 | 51 | 58 | 71 | 80 |
| **ETS_s20** | 02 | 03 | 05 | 07 | 10 | 12 | 17 | 18 | 20 | 21 | 24 | 25 | 28 | 33 | 35 | 41 | 51 | 58 | 71 | 80 |
| **NPTS_s20** | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 32 | 34 | 46 | 50 | 54 | 56 | 61 | 63 | 64 | 69 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 46 | 50 | 54 | 56 | 61 | 63 | 64 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 05, 21
- **≥5/6 models**: (6 numbers) 02, 05, 12, 21, 28, 71
- **≥4/6 models**: (18 numbers) 02, 03, 05, 07, 10, 12, 17, 18, 21, 24, 25, 28, 33, 35, 51, 58, 71, 80
- **≥3/6 models**: (22 numbers) 02, 03, 05, 07, 10, 12, 17, 18, 20, 21, 24, 25, 28, 32, 33, 34, 35, 41, 51, 58, 71, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 05 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 28 | 5/6 █████ |
| 12 | 5/6 █████ |
| 71 | 5/6 █████ |
| 35 | 4/6 ████ |
| 25 | 4/6 ████ |
| 51 | 4/6 ████ |
| 18 | 4/6 ████ |
| 58 | 4/6 ████ |
| 07 | 4/6 ████ |
| 17 | 4/6 ████ |
| 24 | 4/6 ████ |
| 33 | 4/6 ████ |
| 03 | 4/6 ████ |
| 10 | 4/6 ████ |
| 80 | 4/6 ████ |
| 41 | 3/6 ███ |
| 34 | 3/6 ███ |
| 20 | 3/6 ███ |
| 32 | 3/6 ███ |
| 27 | 2/6 ██ |
| 56 | 2/6 ██ |
| 63 | 2/6 ██ |
| 46 | 2/6 ██ |
| 14 | 2/6 ██ |
| 50 | 2/6 ██ |
| 64 | 2/6 ██ |
| 61 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
