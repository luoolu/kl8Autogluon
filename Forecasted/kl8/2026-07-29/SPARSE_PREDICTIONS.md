# KL8 Sparse Statistical Predictions — 2026-07-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2020 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 06 | 14 | 17 | 18 | 19 | 27 | 29 | 30 | 34 | 42 | 44 | 46 | 53 | 55 | 62 | 67 | 73 | 74 | 75 |
| **Theta_s20** | 06 | 12 | 14 | 18 | 19 | 27 | 29 | 30 | 39 | 42 | 44 | 46 | 53 | 55 | 59 | 62 | 67 | 73 | 74 | 75 |
| **Theta_s40** | 02 | 06 | 12 | 18 | 19 | 27 | 30 | 39 | 42 | 44 | 46 | 49 | 53 | 55 | 59 | 61 | 62 | 69 | 73 | 75 |
| **ETS_s20** | 06 | 12 | 14 | 18 | 19 | 27 | 29 | 30 | 39 | 42 | 44 | 46 | 53 | 55 | 59 | 62 | 67 | 73 | 74 | 75 |
| **NPTS_s20** | 02 | 11 | 12 | 14 | 15 | 20 | 21 | 27 | 33 | 34 | 35 | 43 | 46 | 52 | 53 | 57 | 62 | 68 | 73 | 80 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 15 | 20 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 27, 46, 53, 62, 73
- **≥5/6 models**: (7 numbers) 12, 14, 27, 46, 53, 62, 73
- **≥4/6 models**: (15 numbers) 06, 12, 14, 18, 19, 27, 30, 42, 44, 46, 53, 55, 62, 73, 75
- **≥3/6 models**: (22 numbers) 02, 06, 12, 14, 18, 19, 27, 29, 30, 34, 39, 42, 44, 46, 53, 55, 59, 62, 67, 73, 74, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 62 | 6/6 ██████ |
| 46 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 14 | 5/6 █████ |
| 12 | 5/6 █████ |
| 42 | 4/6 ████ |
| 75 | 4/6 ████ |
| 18 | 4/6 ████ |
| 19 | 4/6 ████ |
| 44 | 4/6 ████ |
| 55 | 4/6 ████ |
| 06 | 4/6 ████ |
| 30 | 4/6 ████ |
| 29 | 3/6 ███ |
| 74 | 3/6 ███ |
| 34 | 3/6 ███ |
| 67 | 3/6 ███ |
| 39 | 3/6 ███ |
| 59 | 3/6 ███ |
| 02 | 3/6 ███ |
| 69 | 2/6 ██ |
| 11 | 2/6 ██ |
| 68 | 2/6 ██ |
| 33 | 2/6 ██ |
| 52 | 2/6 ██ |
| 15 | 2/6 ██ |
| 80 | 2/6 ██ |
| 57 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
