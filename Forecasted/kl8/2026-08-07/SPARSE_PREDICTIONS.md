# KL8 Sparse Statistical Predictions — 2026-08-07

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2029 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 10 | 12 | 13 | 16 | 17 | 19 | 28 | 32 | 33 | 37 | 38 | 51 | 60 | 64 | 70 | 73 | 76 | 77 | 79 |
| **Theta_s20** | 02 | 10 | 12 | 16 | 17 | 19 | 27 | 28 | 29 | 32 | 37 | 42 | 44 | 46 | 51 | 59 | 64 | 70 | 73 | 79 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 17 | 19 | 27 | 28 | 29 | 32 | 37 | 39 | 42 | 44 | 45 | 46 | 51 | 53 | 59 | 73 |
| **ETS_s20** | 02 | 10 | 12 | 16 | 17 | 19 | 27 | 28 | 29 | 32 | 37 | 42 | 44 | 46 | 51 | 59 | 64 | 70 | 73 | 79 |
| **NPTS_s20** | 02 | 09 | 11 | 12 | 15 | 21 | 27 | 32 | 33 | 34 | 35 | 43 | 46 | 52 | 53 | 57 | 61 | 62 | 68 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 27 | 32 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 12, 32, 73
- **≥5/6 models**: (6 numbers) 02, 12, 27, 32, 46, 73
- **≥4/6 models**: (12 numbers) 02, 10, 12, 17, 19, 27, 28, 32, 37, 46, 51, 73
- **≥3/6 models**: (22 numbers) 02, 10, 12, 16, 17, 19, 27, 28, 29, 32, 33, 37, 42, 44, 46, 51, 53, 59, 64, 70, 73, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 32 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 46 | 5/6 █████ |
| 27 | 5/6 █████ |
| 28 | 4/6 ████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 37 | 4/6 ████ |
| 19 | 4/6 ████ |
| 17 | 4/6 ████ |
| 16 | 3/6 ███ |
| 70 | 3/6 ███ |
| 64 | 3/6 ███ |
| 79 | 3/6 ███ |
| 33 | 3/6 ███ |
| 42 | 3/6 ███ |
| 44 | 3/6 ███ |
| 59 | 3/6 ███ |
| 29 | 3/6 ███ |
| 53 | 3/6 ███ |
| 11 | 2/6 ██ |
| 68 | 2/6 ██ |
| 21 | 2/6 ██ |
| 62 | 2/6 ██ |
| 52 | 2/6 ██ |
| 35 | 2/6 ██ |
| 34 | 2/6 ██ |
| 57 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
