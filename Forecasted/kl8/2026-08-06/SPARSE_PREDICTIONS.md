# KL8 Sparse Statistical Predictions — 2026-08-06

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2028 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 10 | 16 | 17 | 19 | 21 | 28 | 32 | 33 | 39 | 44 | 46 | 51 | 59 | 60 | 64 | 65 | 70 | 76 | 79 |
| **Theta_s20** | 02 | 04 | 10 | 17 | 19 | 21 | 27 | 28 | 29 | 32 | 39 | 42 | 44 | 46 | 51 | 53 | 59 | 64 | 76 | 79 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 17 | 18 | 19 | 27 | 29 | 32 | 33 | 39 | 40 | 42 | 44 | 46 | 51 | 53 | 59 | 73 |
| **ETS_s20** | 02 | 04 | 10 | 17 | 19 | 21 | 27 | 28 | 29 | 32 | 39 | 42 | 44 | 46 | 51 | 53 | 59 | 64 | 76 | 79 |
| **NPTS_s20** | 02 | 09 | 11 | 15 | 21 | 27 | 32 | 34 | 35 | 41 | 43 | 46 | 52 | 53 | 57 | 61 | 62 | 65 | 68 | 73 |
| **NPTS_s40** | 02 | 11 | 14 | 15 | 20 | 21 | 27 | 32 | 33 | 34 | 35 | 41 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 32, 46
- **≥5/6 models**: (6 numbers) 02, 21, 27, 32, 46, 53
- **≥4/6 models**: (13 numbers) 02, 10, 17, 19, 21, 27, 32, 39, 44, 46, 51, 53, 59
- **≥3/6 models**: (22 numbers) 02, 04, 10, 17, 19, 21, 27, 28, 29, 32, 33, 39, 42, 44, 46, 51, 53, 59, 64, 73, 76, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 32 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 46 | 6/6 ██████ |
| 21 | 5/6 █████ |
| 27 | 5/6 █████ |
| 53 | 5/6 █████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 19 | 4/6 ████ |
| 17 | 4/6 ████ |
| 39 | 4/6 ████ |
| 44 | 4/6 ████ |
| 59 | 4/6 ████ |
| 64 | 3/6 ███ |
| 76 | 3/6 ███ |
| 28 | 3/6 ███ |
| 79 | 3/6 ███ |
| 33 | 3/6 ███ |
| 42 | 3/6 ███ |
| 29 | 3/6 ███ |
| 04 | 3/6 ███ |
| 73 | 3/6 ███ |
| 65 | 2/6 ██ |
| 62 | 2/6 ██ |
| 68 | 2/6 ██ |
| 11 | 2/6 ██ |
| 41 | 2/6 ██ |
| 15 | 2/6 ██ |
| 57 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
