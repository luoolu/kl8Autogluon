# KL8 Sparse Statistical Predictions — 2026-08-02

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2024 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 10 | 12 | 17 | 24 | 26 | 27 | 29 | 32 | 40 | 42 | 44 | 45 | 50 | 51 | 53 | 67 | 73 | 74 |
| **Theta_s20** | 02 | 04 | 10 | 12 | 17 | 24 | 27 | 29 | 32 | 40 | 42 | 44 | 45 | 49 | 51 | 53 | 67 | 73 | 74 | 75 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 17 | 18 | 27 | 29 | 32 | 40 | 42 | 44 | 45 | 49 | 51 | 53 | 62 | 67 | 73 | 75 |
| **ETS_s20** | 02 | 04 | 10 | 12 | 17 | 24 | 27 | 29 | 32 | 40 | 42 | 44 | 45 | 49 | 51 | 53 | 67 | 73 | 74 | 75 |
| **NPTS_s20** | 02 | 05 | 11 | 12 | 14 | 15 | 20 | 21 | 27 | 32 | 33 | 34 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 27 | 32 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (6 numbers) 02, 12, 27, 32, 53, 73
- **≥5/6 models**: (6 numbers) 02, 12, 27, 32, 53, 73
- **≥4/6 models**: (16 numbers) 02, 04, 10, 12, 17, 27, 29, 32, 40, 42, 44, 45, 51, 53, 67, 73
- **≥3/6 models**: (21 numbers) 02, 04, 10, 12, 17, 24, 27, 29, 32, 40, 42, 44, 45, 49, 51, 53, 62, 67, 73, 74, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 32 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 42 | 4/6 ████ |
| 29 | 4/6 ████ |
| 40 | 4/6 ████ |
| 17 | 4/6 ████ |
| 67 | 4/6 ████ |
| 44 | 4/6 ████ |
| 51 | 4/6 ████ |
| 04 | 4/6 ████ |
| 10 | 4/6 ████ |
| 45 | 4/6 ████ |
| 24 | 3/6 ███ |
| 74 | 3/6 ███ |
| 75 | 3/6 ███ |
| 49 | 3/6 ███ |
| 62 | 3/6 ███ |
| 21 | 2/6 ██ |
| 11 | 2/6 ██ |
| 14 | 2/6 ██ |
| 68 | 2/6 ██ |
| 52 | 2/6 ██ |
| 34 | 2/6 ██ |
| 57 | 2/6 ██ |
| 33 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
