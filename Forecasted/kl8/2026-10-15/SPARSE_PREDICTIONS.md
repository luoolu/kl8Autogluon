# KL8 Sparse Statistical Predictions — 2026-10-15

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2094 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 09 | 10 | 14 | 20 | 23 | 27 | 31 | 35 | 40 | 41 | 44 | 45 | 51 | 52 | 54 | 63 | 65 | 68 | 76 |
| **Theta_s20** | 02 | 07 | 09 | 20 | 31 | 35 | 40 | 41 | 44 | 45 | 50 | 51 | 52 | 54 | 59 | 63 | 65 | 68 | 73 | 76 |
| **Theta_s40** | 02 | 07 | 09 | 20 | 31 | 35 | 41 | 44 | 50 | 51 | 52 | 54 | 59 | 61 | 62 | 63 | 65 | 68 | 73 | 76 |
| **ETS_s20** | 02 | 07 | 09 | 20 | 31 | 35 | 40 | 41 | 44 | 45 | 50 | 51 | 52 | 54 | 59 | 63 | 65 | 68 | 73 | 76 |
| **NPTS_s20** | 02 | 09 | 12 | 13 | 14 | 20 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 09, 41
- **≥5/6 models**: (6 numbers) 02, 09, 20, 41, 50, 73
- **≥4/6 models**: (17 numbers) 02, 07, 09, 20, 31, 35, 41, 44, 50, 51, 52, 54, 63, 65, 68, 73, 76
- **≥3/6 models**: (22 numbers) 02, 07, 09, 14, 20, 27, 31, 35, 40, 41, 44, 45, 50, 51, 52, 54, 59, 63, 65, 68, 73, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 73 | 5/6 █████ |
| 50 | 5/6 █████ |
| 02 | 5/6 █████ |
| 76 | 4/6 ████ |
| 35 | 4/6 ████ |
| 31 | 4/6 ████ |
| 54 | 4/6 ████ |
| 51 | 4/6 ████ |
| 52 | 4/6 ████ |
| 63 | 4/6 ████ |
| 44 | 4/6 ████ |
| 68 | 4/6 ████ |
| 65 | 4/6 ████ |
| 07 | 4/6 ████ |
| 40 | 3/6 ███ |
| 14 | 3/6 ███ |
| 27 | 3/6 ███ |
| 45 | 3/6 ███ |
| 59 | 3/6 ███ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 58 | 2/6 ██ |
| 34 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 13 | 2/6 ██ |
| 64 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
