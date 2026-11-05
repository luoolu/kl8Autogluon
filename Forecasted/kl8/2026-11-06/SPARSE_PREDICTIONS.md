# KL8 Sparse Statistical Predictions — 2026-11-06

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2116 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 07 | 16 | 21 | 24 | 25 | 33 | 36 | 43 | 44 | 45 | 52 | 56 | 57 | 58 | 61 | 64 | 68 | 75 |
| **Theta_s20** | 03 | 05 | 07 | 16 | 24 | 25 | 33 | 34 | 43 | 44 | 47 | 52 | 56 | 58 | 61 | 68 | 72 | 73 | 75 | 78 |
| **Theta_s40** | 05 | 07 | 09 | 11 | 16 | 24 | 25 | 43 | 44 | 47 | 50 | 52 | 56 | 58 | 61 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 03 | 05 | 07 | 16 | 24 | 25 | 33 | 34 | 43 | 44 | 47 | 52 | 56 | 58 | 61 | 68 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 11 | 12 | 16 | 18 | 21 | 25 | 27 | 41 | 46 | 53 | 57 | 59 | 61 | 63 | 66 | 73 | 74 | 80 |
| **NPTS_s40** | 02 | 07 | 09 | 11 | 12 | 13 | 21 | 27 | 41 | 46 | 53 | 56 | 57 | 59 | 61 | 63 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 07, 61
- **≥5/6 models**: (6 numbers) 07, 16, 25, 56, 61, 73
- **≥4/6 models**: (14 numbers) 05, 07, 16, 24, 25, 43, 44, 52, 56, 58, 61, 68, 73, 75
- **≥3/6 models**: (22 numbers) 03, 05, 07, 11, 16, 21, 24, 25, 33, 43, 44, 47, 52, 56, 57, 58, 61, 68, 72, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 07 | 6/6 ██████ |
| 61 | 6/6 ██████ |
| 16 | 5/6 █████ |
| 25 | 5/6 █████ |
| 56 | 5/6 █████ |
| 73 | 5/6 █████ |
| 75 | 4/6 ████ |
| 43 | 4/6 ████ |
| 05 | 4/6 ████ |
| 58 | 4/6 ████ |
| 68 | 4/6 ████ |
| 24 | 4/6 ████ |
| 52 | 4/6 ████ |
| 44 | 4/6 ████ |
| 33 | 3/6 ███ |
| 21 | 3/6 ███ |
| 57 | 3/6 ███ |
| 03 | 3/6 ███ |
| 78 | 3/6 ███ |
| 47 | 3/6 ███ |
| 72 | 3/6 ███ |
| 11 | 3/6 ███ |
| 34 | 2/6 ██ |
| 09 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 02 | 2/6 ██ |
| 74 | 2/6 ██ |
| 63 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
