# KL8 Sparse Statistical Predictions — 2026-07-04

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1995 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 08 | 11 | 16 | 20 | 21 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 51 | 54 | 55 | 61 | 62 | 80 |
| **Theta_s20** | 02 | 05 | 08 | 09 | 11 | 16 | 20 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 44 | 51 | 54 | 55 | 61 | 62 |
| **Theta_s40** | 02 | 08 | 09 | 11 | 12 | 16 | 17 | 18 | 23 | 24 | 27 | 30 | 31 | 33 | 39 | 44 | 54 | 61 | 66 | 77 |
| **ETS_s20** | 02 | 05 | 08 | 09 | 11 | 16 | 20 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 44 | 51 | 54 | 55 | 61 | 62 |
| **NPTS_s20** | 02 | 05 | 06 | 07 | 11 | 13 | 20 | 27 | 33 | 34 | 35 | 37 | 41 | 46 | 53 | 57 | 68 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 11 | 13 | 20 | 26 | 27 | 33 | 34 | 35 | 37 | 41 | 46 | 53 | 57 | 58 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 11, 27, 33
- **≥5/6 models**: (5 numbers) 02, 11, 20, 27, 33
- **≥4/6 models**: (14 numbers) 02, 05, 08, 11, 16, 20, 23, 24, 27, 30, 31, 33, 54, 61
- **≥3/6 models**: (21 numbers) 02, 05, 08, 09, 11, 16, 20, 23, 24, 25, 27, 30, 31, 33, 44, 51, 54, 55, 61, 62, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 11 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 30 | 4/6 ████ |
| 61 | 4/6 ████ |
| 31 | 4/6 ████ |
| 16 | 4/6 ████ |
| 23 | 4/6 ████ |
| 08 | 4/6 ████ |
| 05 | 4/6 ████ |
| 24 | 4/6 ████ |
| 54 | 4/6 ████ |
| 55 | 3/6 ███ |
| 25 | 3/6 ███ |
| 51 | 3/6 ███ |
| 62 | 3/6 ███ |
| 80 | 3/6 ███ |
| 09 | 3/6 ███ |
| 44 | 3/6 ███ |
| 71 | 2/6 ██ |
| 46 | 2/6 ██ |
| 35 | 2/6 ██ |
| 68 | 2/6 ██ |
| 53 | 2/6 ██ |
| 73 | 2/6 ██ |
| 34 | 2/6 ██ |
| 13 | 2/6 ██ |
| 07 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
