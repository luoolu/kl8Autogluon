# KL8 Sparse Statistical Predictions — 2026-10-30

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2109 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 09 | 14 | 19 | 22 | 25 | 27 | 41 | 47 | 50 | 53 | 55 | 56 | 58 | 61 | 66 | 68 | 73 | 75 | 79 |
| **Theta_s20** | 01 | 05 | 09 | 19 | 22 | 27 | 41 | 44 | 47 | 50 | 55 | 56 | 58 | 61 | 66 | 68 | 70 | 72 | 73 | 75 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 22 | 27 | 41 | 44 | 47 | 50 | 52 | 55 | 56 | 61 | 66 | 68 | 72 | 73 | 75 |
| **ETS_s20** | 01 | 05 | 09 | 19 | 22 | 27 | 41 | 44 | 47 | 50 | 55 | 56 | 58 | 61 | 66 | 68 | 70 | 72 | 73 | 75 |
| **NPTS_s20** | 02 | 08 | 11 | 12 | 20 | 21 | 26 | 27 | 35 | 41 | 46 | 53 | 56 | 57 | 58 | 66 | 69 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 32 | 41 | 46 | 53 | 56 | 57 | 58 | 66 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 27, 41, 56, 66, 73
- **≥5/6 models**: (7 numbers) 09, 27, 41, 56, 58, 66, 73
- **≥4/6 models**: (14 numbers) 09, 22, 27, 41, 47, 50, 55, 56, 58, 61, 66, 68, 73, 75
- **≥3/6 models**: (21 numbers) 01, 05, 08, 09, 19, 22, 27, 41, 44, 47, 50, 53, 55, 56, 58, 61, 66, 68, 72, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 66 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 09 | 5/6 █████ |
| 58 | 5/6 █████ |
| 75 | 4/6 ████ |
| 22 | 4/6 ████ |
| 47 | 4/6 ████ |
| 61 | 4/6 ████ |
| 50 | 4/6 ████ |
| 55 | 4/6 ████ |
| 68 | 4/6 ████ |
| 05 | 3/6 ███ |
| 19 | 3/6 ███ |
| 53 | 3/6 ███ |
| 72 | 3/6 ███ |
| 01 | 3/6 ███ |
| 44 | 3/6 ███ |
| 08 | 3/6 ███ |
| 70 | 2/6 ██ |
| 11 | 2/6 ██ |
| 02 | 2/6 ██ |
| 12 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 57 | 2/6 ██ |
| 21 | 2/6 ██ |
| 71 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
