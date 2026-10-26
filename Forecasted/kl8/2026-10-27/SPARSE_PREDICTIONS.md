# KL8 Sparse Statistical Predictions — 2026-10-27

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2106 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 07 | 09 | 11 | 16 | 18 | 25 | 27 | 29 | 34 | 41 | 43 | 44 | 53 | 56 | 61 | 63 | 72 | 74 | 78 |
| **Theta_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 22 | 27 | 31 | 34 | 41 | 43 | 44 | 52 | 61 | 63 | 70 | 72 | 74 | 78 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 15 | 27 | 31 | 35 | 41 | 43 | 44 | 52 | 60 | 61 | 63 | 66 | 72 | 73 | 78 |
| **ETS_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 22 | 27 | 31 | 34 | 41 | 43 | 44 | 52 | 61 | 63 | 70 | 72 | 74 | 78 |
| **NPTS_s20** | 02 | 08 | 12 | 13 | 21 | 25 | 26 | 27 | 29 | 35 | 41 | 46 | 51 | 53 | 56 | 64 | 66 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 35 | 41 | 46 | 50 | 53 | 56 | 59 | 64 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 41
- **≥5/6 models**: (5 numbers) 08, 09, 27, 41, 74
- **≥4/6 models**: (14 numbers) 01, 07, 08, 09, 11, 27, 41, 43, 44, 61, 63, 72, 74, 78
- **≥3/6 models**: (22 numbers) 01, 07, 08, 09, 11, 15, 27, 31, 34, 35, 41, 43, 44, 52, 53, 56, 61, 63, 72, 73, 74, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 09 | 5/6 █████ |
| 74 | 5/6 █████ |
| 08 | 5/6 █████ |
| 44 | 4/6 ████ |
| 61 | 4/6 ████ |
| 78 | 4/6 ████ |
| 11 | 4/6 ████ |
| 07 | 4/6 ████ |
| 43 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 63 | 4/6 ████ |
| 34 | 3/6 ███ |
| 53 | 3/6 ███ |
| 56 | 3/6 ███ |
| 52 | 3/6 ███ |
| 15 | 3/6 ███ |
| 31 | 3/6 ███ |
| 73 | 3/6 ███ |
| 35 | 3/6 ███ |
| 29 | 2/6 ██ |
| 25 | 2/6 ██ |
| 22 | 2/6 ██ |
| 70 | 2/6 ██ |
| 66 | 2/6 ██ |
| 02 | 2/6 ██ |
| 12 | 2/6 ██ |
| 26 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
