# KL8 Sparse Statistical Predictions — 2026-07-01

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1992 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 08 | 09 | 16 | 20 | 21 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 35 | 39 | 41 | 44 | 55 | 61 |
| **Theta_s20** | 02 | 06 | 08 | 09 | 16 | 20 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 35 | 38 | 39 | 41 | 44 | 49 | 61 |
| **Theta_s40** | 02 | 08 | 09 | 12 | 16 | 18 | 23 | 24 | 27 | 30 | 31 | 33 | 35 | 38 | 39 | 41 | 49 | 57 | 66 | 77 |
| **ETS_s20** | 02 | 06 | 08 | 09 | 16 | 20 | 23 | 24 | 25 | 27 | 30 | 31 | 33 | 35 | 38 | 39 | 41 | 44 | 49 | 61 |
| **NPTS_s20** | 01 | 02 | 11 | 13 | 20 | 26 | 27 | 32 | 33 | 35 | 37 | 46 | 53 | 57 | 58 | 63 | 68 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 37 | 46 | 53 | 57 | 58 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 27, 33, 35
- **≥5/6 models**: (5 numbers) 02, 20, 27, 33, 35
- **≥4/6 models**: (14 numbers) 02, 08, 09, 16, 20, 23, 24, 27, 30, 31, 33, 35, 39, 41
- **≥3/6 models**: (21 numbers) 02, 06, 08, 09, 16, 20, 23, 24, 25, 27, 30, 31, 33, 35, 38, 39, 41, 44, 49, 57, 61


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 31 | 4/6 ████ |
| 16 | 4/6 ████ |
| 41 | 4/6 ████ |
| 39 | 4/6 ████ |
| 08 | 4/6 ████ |
| 24 | 4/6 ████ |
| 23 | 4/6 ████ |
| 09 | 4/6 ████ |
| 30 | 4/6 ████ |
| 25 | 3/6 ███ |
| 06 | 3/6 ███ |
| 61 | 3/6 ███ |
| 44 | 3/6 ███ |
| 38 | 3/6 ███ |
| 49 | 3/6 ███ |
| 57 | 3/6 ███ |
| 71 | 2/6 ██ |
| 11 | 2/6 ██ |
| 46 | 2/6 ██ |
| 37 | 2/6 ██ |
| 53 | 2/6 ██ |
| 80 | 2/6 ██ |
| 58 | 2/6 ██ |
| 73 | 2/6 ██ |
| 26 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
