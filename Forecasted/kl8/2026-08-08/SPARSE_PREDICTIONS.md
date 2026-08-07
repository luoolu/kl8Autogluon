# KL8 Sparse Statistical Predictions — 2026-08-08

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2030 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 10 | 11 | 14 | 16 | 18 | 23 | 28 | 32 | 35 | 37 | 45 | 47 | 51 | 53 | 59 | 67 | 70 | 73 |
| **Theta_s20** | 02 | 04 | 10 | 11 | 12 | 16 | 17 | 18 | 28 | 32 | 37 | 42 | 45 | 47 | 51 | 53 | 59 | 67 | 70 | 73 |
| **Theta_s40** | 02 | 04 | 10 | 11 | 12 | 16 | 17 | 18 | 27 | 32 | 37 | 39 | 42 | 44 | 45 | 46 | 51 | 53 | 59 | 73 |
| **ETS_s20** | 02 | 04 | 10 | 11 | 12 | 16 | 17 | 18 | 28 | 32 | 37 | 42 | 45 | 47 | 51 | 53 | 59 | 67 | 70 | 73 |
| **NPTS_s20** | 02 | 09 | 11 | 12 | 14 | 21 | 27 | 32 | 33 | 34 | 35 | 43 | 46 | 52 | 53 | 57 | 61 | 62 | 68 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 27 | 32 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 11, 32, 53, 73
- **≥5/6 models**: (6 numbers) 02, 11, 12, 32, 53, 73
- **≥4/6 models**: (14 numbers) 02, 04, 10, 11, 12, 16, 18, 32, 37, 45, 51, 53, 59, 73
- **≥3/6 models**: (24 numbers) 02, 04, 10, 11, 12, 14, 16, 17, 18, 27, 28, 32, 35, 37, 42, 45, 46, 47, 51, 53, 59, 67, 70, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 32 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 12 | 5/6 █████ |
| 16 | 4/6 ████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 37 | 4/6 ████ |
| 45 | 4/6 ████ |
| 59 | 4/6 ████ |
| 04 | 4/6 ████ |
| 18 | 4/6 ████ |
| 28 | 3/6 ███ |
| 47 | 3/6 ███ |
| 14 | 3/6 ███ |
| 70 | 3/6 ███ |
| 35 | 3/6 ███ |
| 67 | 3/6 ███ |
| 42 | 3/6 ███ |
| 17 | 3/6 ███ |
| 27 | 3/6 ███ |
| 46 | 3/6 ███ |
| 21 | 2/6 ██ |
| 62 | 2/6 ██ |
| 68 | 2/6 ██ |
| 57 | 2/6 ██ |
| 52 | 2/6 ██ |
| 33 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
