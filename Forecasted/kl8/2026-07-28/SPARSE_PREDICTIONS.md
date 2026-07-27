# KL8 Sparse Statistical Predictions — 2026-07-28

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2019 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 06 | 12 | 18 | 19 | 27 | 30 | 39 | 42 | 44 | 46 | 47 | 49 | 51 | 53 | 62 | 73 | 74 | 75 |
| **Theta_s20** | 02 | 06 | 12 | 18 | 19 | 27 | 30 | 37 | 39 | 42 | 44 | 46 | 49 | 51 | 53 | 62 | 69 | 73 | 74 | 75 |
| **Theta_s40** | 02 | 06 | 12 | 18 | 19 | 23 | 27 | 30 | 37 | 39 | 42 | 44 | 46 | 49 | 61 | 62 | 69 | 73 | 74 | 75 |
| **ETS_s20** | 02 | 06 | 12 | 18 | 19 | 27 | 30 | 37 | 39 | 42 | 44 | 46 | 49 | 51 | 53 | 62 | 69 | 73 | 74 | 75 |
| **NPTS_s20** | 02 | 11 | 14 | 15 | 20 | 21 | 27 | 33 | 34 | 35 | 43 | 46 | 52 | 53 | 57 | 62 | 68 | 69 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 11 | 14 | 20 | 21 | 26 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 62 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 27, 46, 62, 73
- **≥5/6 models**: (7 numbers) 02, 27, 46, 53, 62, 69, 73
- **≥4/6 models**: (18 numbers) 02, 06, 12, 18, 19, 27, 30, 39, 42, 44, 46, 49, 53, 62, 69, 73, 74, 75
- **≥3/6 models**: (20 numbers) 02, 06, 12, 18, 19, 27, 30, 37, 39, 42, 44, 46, 49, 51, 53, 62, 69, 73, 74, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 46 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 62 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 53 | 5/6 █████ |
| 69 | 5/6 █████ |
| 42 | 4/6 ████ |
| 75 | 4/6 ████ |
| 19 | 4/6 ████ |
| 74 | 4/6 ████ |
| 06 | 4/6 ████ |
| 30 | 4/6 ████ |
| 39 | 4/6 ████ |
| 18 | 4/6 ████ |
| 49 | 4/6 ████ |
| 12 | 4/6 ████ |
| 44 | 4/6 ████ |
| 51 | 3/6 ███ |
| 37 | 3/6 ███ |
| 14 | 2/6 ██ |
| 11 | 2/6 ██ |
| 34 | 2/6 ██ |
| 68 | 2/6 ██ |
| 33 | 2/6 ██ |
| 52 | 2/6 ██ |
| 80 | 2/6 ██ |
| 35 | 2/6 ██ |
| 21 | 2/6 ██ |
| 20 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
