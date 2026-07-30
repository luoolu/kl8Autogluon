# KL8 Sparse Statistical Predictions — 2026-07-31

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2022 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 12 | 17 | 18 | 20 | 27 | 29 | 31 | 32 | 40 | 42 | 44 | 45 | 51 | 59 | 67 | 71 | 75 | 79 |
| **Theta_s20** | 02 | 04 | 12 | 17 | 18 | 19 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 45 | 46 | 51 | 59 | 62 | 67 | 75 |
| **Theta_s40** | 02 | 06 | 12 | 17 | 18 | 27 | 29 | 30 | 32 | 37 | 39 | 42 | 44 | 45 | 46 | 59 | 61 | 62 | 73 | 75 |
| **ETS_s20** | 02 | 04 | 12 | 17 | 18 | 19 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 45 | 46 | 51 | 59 | 62 | 67 | 75 |
| **NPTS_s20** | 02 | 05 | 11 | 12 | 14 | 15 | 21 | 27 | 32 | 33 | 34 | 43 | 46 | 52 | 53 | 57 | 62 | 68 | 73 | 80 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 15 | 20 | 21 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 12, 27
- **≥5/6 models**: (6 numbers) 02, 12, 27, 32, 46, 62
- **≥4/6 models**: (14 numbers) 02, 12, 17, 18, 27, 29, 32, 42, 44, 45, 46, 59, 62, 75
- **≥3/6 models**: (20 numbers) 02, 04, 12, 17, 18, 27, 29, 32, 37, 40, 42, 44, 45, 46, 51, 59, 62, 67, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 32 | 5/6 █████ |
| 62 | 5/6 █████ |
| 46 | 5/6 █████ |
| 17 | 4/6 ████ |
| 42 | 4/6 ████ |
| 45 | 4/6 ████ |
| 44 | 4/6 ████ |
| 29 | 4/6 ████ |
| 59 | 4/6 ████ |
| 75 | 4/6 ████ |
| 18 | 4/6 ████ |
| 67 | 3/6 ███ |
| 04 | 3/6 ███ |
| 51 | 3/6 ███ |
| 40 | 3/6 ███ |
| 37 | 3/6 ███ |
| 73 | 3/6 ███ |
| 20 | 2/6 ██ |
| 71 | 2/6 ██ |
| 19 | 2/6 ██ |
| 53 | 2/6 ██ |
| 14 | 2/6 ██ |
| 68 | 2/6 ██ |
| 21 | 2/6 ██ |
| 34 | 2/6 ██ |
| 11 | 2/6 ██ |
| 52 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
