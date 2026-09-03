# KL8 Sparse Statistical Predictions — 2026-09-04

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2057 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 15 | 19 | 21 | 24 | 28 | 31 | 36 | 37 | 42 | 44 | 50 | 55 | 56 | 60 | 61 | 62 | 64 | 65 | 75 | 80 |
| **Theta_s20** | 03 | 14 | 15 | 19 | 21 | 24 | 28 | 36 | 37 | 42 | 44 | 50 | 51 | 55 | 56 | 60 | 61 | 62 | 75 | 80 |
| **Theta_s40** | 03 | 14 | 15 | 17 | 19 | 21 | 24 | 28 | 35 | 36 | 37 | 42 | 44 | 47 | 50 | 51 | 55 | 61 | 75 | 80 |
| **ETS_s20** | 03 | 14 | 15 | 19 | 21 | 24 | 28 | 36 | 37 | 42 | 44 | 50 | 51 | 55 | 56 | 60 | 61 | 62 | 75 | 80 |
| **NPTS_s20** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 41 | 46 | 50 | 52 | 53 | 56 | 59 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 21, 28, 50
- **≥5/6 models**: (6 numbers) 14, 15, 21, 28, 50, 56
- **≥4/6 models**: (16 numbers) 14, 15, 19, 21, 24, 28, 36, 37, 42, 44, 50, 55, 56, 61, 75, 80
- **≥3/6 models**: (20 numbers) 03, 14, 15, 19, 21, 24, 28, 36, 37, 42, 44, 50, 51, 55, 56, 60, 61, 62, 75, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 50 | 6/6 ██████ |
| 28 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 56 | 5/6 █████ |
| 15 | 5/6 █████ |
| 14 | 5/6 █████ |
| 55 | 4/6 ████ |
| 75 | 4/6 ████ |
| 61 | 4/6 ████ |
| 36 | 4/6 ████ |
| 19 | 4/6 ████ |
| 80 | 4/6 ████ |
| 24 | 4/6 ████ |
| 37 | 4/6 ████ |
| 44 | 4/6 ████ |
| 42 | 4/6 ████ |
| 62 | 3/6 ███ |
| 60 | 3/6 ███ |
| 03 | 3/6 ███ |
| 51 | 3/6 ███ |
| 35 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 02 | 2/6 ██ |
| 73 | 2/6 ██ |
| 41 | 2/6 ██ |
| 69 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
