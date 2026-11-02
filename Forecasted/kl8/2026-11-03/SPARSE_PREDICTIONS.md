# KL8 Sparse Statistical Predictions — 2026-11-03

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2113 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 05 | 16 | 17 | 22 | 24 | 25 | 26 | 40 | 43 | 50 | 51 | 52 | 58 | 64 | 68 | 71 | 75 | 78 |
| **Theta_s20** | 03 | 05 | 09 | 16 | 17 | 22 | 25 | 26 | 27 | 40 | 43 | 50 | 52 | 56 | 58 | 61 | 66 | 68 | 75 | 78 |
| **Theta_s40** | 02 | 05 | 09 | 16 | 17 | 22 | 27 | 43 | 50 | 51 | 52 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 03 | 05 | 09 | 16 | 17 | 22 | 25 | 26 | 27 | 40 | 43 | 50 | 52 | 56 | 58 | 61 | 66 | 68 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 12 | 14 | 18 | 20 | 21 | 25 | 27 | 29 | 41 | 46 | 53 | 58 | 59 | 63 | 66 | 69 | 73 | 74 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 25 | 26 | 27 | 41 | 46 | 53 | 56 | 58 | 59 | 63 | 66 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 58
- **≥5/6 models**: (4 numbers) 25, 27, 58, 66
- **≥4/6 models**: (18 numbers) 02, 05, 09, 16, 17, 22, 25, 26, 27, 43, 50, 52, 56, 58, 66, 68, 75, 78
- **≥3/6 models**: (22 numbers) 02, 03, 05, 09, 16, 17, 22, 25, 26, 27, 40, 43, 50, 52, 56, 58, 61, 66, 68, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 58 | 6/6 ██████ |
| 25 | 5/6 █████ |
| 27 | 5/6 █████ |
| 66 | 5/6 █████ |
| 50 | 4/6 ████ |
| 05 | 4/6 ████ |
| 75 | 4/6 ████ |
| 26 | 4/6 ████ |
| 68 | 4/6 ████ |
| 52 | 4/6 ████ |
| 43 | 4/6 ████ |
| 22 | 4/6 ████ |
| 16 | 4/6 ████ |
| 02 | 4/6 ████ |
| 17 | 4/6 ████ |
| 78 | 4/6 ████ |
| 09 | 4/6 ████ |
| 56 | 4/6 ████ |
| 03 | 3/6 ███ |
| 40 | 3/6 ███ |
| 61 | 3/6 ███ |
| 73 | 3/6 ███ |
| 71 | 2/6 ██ |
| 51 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 41 | 2/6 ██ |
| 74 | 2/6 ██ |
| 63 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
