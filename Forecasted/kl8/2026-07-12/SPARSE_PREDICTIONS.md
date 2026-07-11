# KL8 Sparse Statistical Predictions — 2026-07-12

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2003 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 06 | 10 | 12 | 19 | 23 | 28 | 33 | 39 | 42 | 48 | 49 | 53 | 59 | 63 | 64 | 68 | 72 | 73 |
| **Theta_s20** | 01 | 02 | 12 | 19 | 23 | 27 | 30 | 33 | 35 | 39 | 49 | 53 | 54 | 59 | 63 | 64 | 72 | 73 | 76 | 77 |
| **Theta_s40** | 01 | 02 | 12 | 19 | 23 | 27 | 30 | 33 | 35 | 38 | 39 | 49 | 53 | 54 | 59 | 61 | 63 | 73 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 12 | 19 | 23 | 27 | 30 | 33 | 35 | 39 | 49 | 53 | 54 | 59 | 63 | 64 | 72 | 73 | 76 | 77 |
| **NPTS_s20** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 37 | 41 | 46 | 52 | 53 | 62 | 68 | 71 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 53 | 62 | 68 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 12, 33, 53
- **≥5/6 models**: (7 numbers) 02, 12, 27, 33, 35, 53, 73
- **≥4/6 models**: (14 numbers) 01, 02, 12, 19, 23, 27, 33, 35, 39, 49, 53, 59, 63, 73
- **≥3/6 models**: (21 numbers) 01, 02, 12, 19, 23, 27, 30, 33, 35, 39, 49, 53, 54, 59, 63, 64, 68, 72, 73, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 27 | 5/6 █████ |
| 35 | 5/6 █████ |
| 59 | 4/6 ████ |
| 49 | 4/6 ████ |
| 01 | 4/6 ████ |
| 63 | 4/6 ████ |
| 39 | 4/6 ████ |
| 23 | 4/6 ████ |
| 19 | 4/6 ████ |
| 64 | 3/6 ███ |
| 72 | 3/6 ███ |
| 68 | 3/6 ███ |
| 30 | 3/6 ███ |
| 76 | 3/6 ███ |
| 54 | 3/6 ███ |
| 77 | 3/6 ███ |
| 11 | 2/6 ██ |
| 20 | 2/6 ██ |
| 71 | 2/6 ██ |
| 46 | 2/6 ██ |
| 25 | 2/6 ██ |
| 26 | 2/6 ██ |
| 62 | 2/6 ██ |
| 14 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
