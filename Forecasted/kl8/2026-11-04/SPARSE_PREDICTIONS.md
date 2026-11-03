# KL8 Sparse Statistical Predictions — 2026-11-04

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2114 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 19 | 25 | 26 | 34 | 43 | 45 | 50 | 52 | 54 | 56 | 57 | 58 | 62 | 64 | 68 | 73 | 75 | 78 |
| **Theta_s20** | 05 | 09 | 16 | 19 | 22 | 25 | 27 | 34 | 43 | 50 | 52 | 56 | 58 | 61 | 62 | 66 | 68 | 73 | 75 | 78 |
| **Theta_s40** | 05 | 09 | 25 | 27 | 34 | 43 | 44 | 50 | 51 | 52 | 56 | 58 | 61 | 62 | 66 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 05 | 09 | 16 | 19 | 22 | 25 | 27 | 34 | 43 | 50 | 52 | 56 | 58 | 61 | 62 | 66 | 68 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 12 | 13 | 14 | 21 | 25 | 27 | 29 | 41 | 46 | 53 | 56 | 57 | 58 | 59 | 63 | 66 | 69 | 73 | 74 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 14 | 21 | 25 | 27 | 41 | 46 | 53 | 56 | 58 | 59 | 63 | 66 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 25, 56, 58, 73
- **≥5/6 models**: (6 numbers) 25, 27, 56, 58, 66, 73
- **≥4/6 models**: (16 numbers) 05, 09, 25, 27, 34, 43, 50, 52, 56, 58, 62, 66, 68, 73, 75, 78
- **≥3/6 models**: (18 numbers) 05, 09, 19, 25, 27, 34, 43, 50, 52, 56, 58, 61, 62, 66, 68, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 25 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 58 | 6/6 ██████ |
| 27 | 5/6 █████ |
| 66 | 5/6 █████ |
| 75 | 4/6 ████ |
| 43 | 4/6 ████ |
| 78 | 4/6 ████ |
| 34 | 4/6 ████ |
| 62 | 4/6 ████ |
| 50 | 4/6 ████ |
| 05 | 4/6 ████ |
| 68 | 4/6 ████ |
| 52 | 4/6 ████ |
| 09 | 4/6 ████ |
| 19 | 3/6 ███ |
| 61 | 3/6 ███ |
| 57 | 2/6 ██ |
| 22 | 2/6 ██ |
| 16 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 02 | 2/6 ██ |
| 63 | 2/6 ██ |
| 53 | 2/6 ██ |
| 21 | 2/6 ██ |
| 74 | 2/6 ██ |
| 41 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
