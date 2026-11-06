# KL8 Sparse Statistical Predictions — 2026-11-07

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2117 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 07 | 16 | 19 | 21 | 25 | 33 | 34 | 42 | 43 | 44 | 45 | 50 | 54 | 56 | 57 | 71 | 73 | 75 |
| **Theta_s20** | 02 | 03 | 05 | 07 | 16 | 19 | 25 | 33 | 34 | 43 | 44 | 45 | 50 | 52 | 56 | 58 | 61 | 68 | 73 | 75 |
| **Theta_s40** | 02 | 05 | 07 | 09 | 16 | 19 | 25 | 34 | 43 | 44 | 50 | 52 | 56 | 58 | 61 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 02 | 03 | 05 | 07 | 16 | 19 | 25 | 33 | 34 | 43 | 44 | 45 | 50 | 52 | 56 | 58 | 61 | 68 | 73 | 75 |
| **NPTS_s20** | 02 | 07 | 11 | 12 | 16 | 21 | 25 | 27 | 41 | 46 | 53 | 57 | 59 | 61 | 63 | 66 | 69 | 73 | 74 | 80 |
| **NPTS_s40** | 02 | 09 | 11 | 12 | 13 | 21 | 27 | 41 | 46 | 53 | 56 | 57 | 59 | 61 | 63 | 69 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 02, 73
- **≥5/6 models**: (7 numbers) 02, 07, 16, 25, 56, 61, 73
- **≥4/6 models**: (14 numbers) 02, 05, 07, 16, 19, 25, 34, 43, 44, 50, 56, 61, 73, 75
- **≥3/6 models**: (21 numbers) 02, 05, 07, 16, 19, 21, 25, 33, 34, 43, 44, 45, 50, 52, 56, 57, 58, 61, 68, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 16 | 5/6 █████ |
| 25 | 5/6 █████ |
| 56 | 5/6 █████ |
| 61 | 5/6 █████ |
| 44 | 4/6 ████ |
| 75 | 4/6 ████ |
| 34 | 4/6 ████ |
| 43 | 4/6 ████ |
| 19 | 4/6 ████ |
| 50 | 4/6 ████ |
| 05 | 4/6 ████ |
| 45 | 3/6 ███ |
| 33 | 3/6 ███ |
| 21 | 3/6 ███ |
| 57 | 3/6 ███ |
| 58 | 3/6 ███ |
| 52 | 3/6 ███ |
| 68 | 3/6 ███ |
| 71 | 2/6 ██ |
| 03 | 2/6 ██ |
| 09 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 74 | 2/6 ██ |
| 63 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
