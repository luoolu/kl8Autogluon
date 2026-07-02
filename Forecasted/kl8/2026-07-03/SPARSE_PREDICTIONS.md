# KL8 Sparse Statistical Predictions — 2026-07-03

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1994 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 05 | 08 | 09 | 16 | 19 | 20 | 24 | 27 | 30 | 31 | 33 | 44 | 47 | 51 | 55 | 61 | 63 | 75 |
| **Theta_s20** | 01 | 02 | 03 | 05 | 08 | 09 | 16 | 17 | 20 | 24 | 27 | 30 | 31 | 33 | 39 | 44 | 47 | 51 | 61 | 66 |
| **Theta_s40** | 02 | 08 | 09 | 11 | 12 | 16 | 17 | 24 | 27 | 30 | 31 | 33 | 37 | 38 | 39 | 44 | 47 | 51 | 61 | 66 |
| **ETS_s20** | 01 | 02 | 03 | 05 | 08 | 09 | 16 | 17 | 20 | 24 | 27 | 30 | 31 | 33 | 39 | 44 | 47 | 51 | 61 | 66 |
| **NPTS_s20** | 02 | 05 | 07 | 11 | 13 | 20 | 27 | 28 | 33 | 34 | 35 | 37 | 41 | 46 | 53 | 57 | 68 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 41 | 46 | 53 | 57 | 58 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 33
- **≥5/6 models**: (4 numbers) 02, 20, 27, 33
- **≥4/6 models**: (16 numbers) 01, 02, 05, 08, 09, 16, 20, 24, 27, 30, 31, 33, 44, 47, 51, 61
- **≥3/6 models**: (21 numbers) 01, 02, 03, 05, 08, 09, 11, 16, 17, 20, 24, 27, 30, 31, 33, 39, 44, 47, 51, 61, 66


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 02 | 5/6 █████ |
| 16 | 4/6 ████ |
| 08 | 4/6 ████ |
| 05 | 4/6 ████ |
| 51 | 4/6 ████ |
| 24 | 4/6 ████ |
| 09 | 4/6 ████ |
| 30 | 4/6 ████ |
| 47 | 4/6 ████ |
| 61 | 4/6 ████ |
| 44 | 4/6 ████ |
| 31 | 4/6 ████ |
| 01 | 4/6 ████ |
| 03 | 3/6 ███ |
| 39 | 3/6 ███ |
| 66 | 3/6 ███ |
| 17 | 3/6 ███ |
| 11 | 3/6 ███ |
| 37 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 35 | 2/6 ██ |
| 53 | 2/6 ██ |
| 80 | 2/6 ██ |
| 73 | 2/6 ██ |
| 68 | 2/6 ██ |
| 41 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
