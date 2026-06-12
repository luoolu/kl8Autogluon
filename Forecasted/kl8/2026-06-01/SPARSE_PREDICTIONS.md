# KL8 Sparse Statistical Predictions — 2026-06-01

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1962 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 06 | 09 | 10 | 11 | 14 | 19 | 20 | 23 | 28 | 31 | 33 | 40 | 47 | 49 | 53 | 54 | 57 | 64 | 66 | 77 |
| **Theta_s20** | 06 | 08 | 09 | 10 | 11 | 14 | 19 | 23 | 33 | 39 | 40 | 47 | 51 | 53 | 54 | 57 | 60 | 64 | 66 | 77 |
| **Theta_s40** | 06 | 09 | 11 | 14 | 18 | 19 | 23 | 26 | 31 | 33 | 38 | 39 | 51 | 53 | 54 | 57 | 60 | 64 | 66 | 77 |
| **ETS_s20** | 06 | 08 | 09 | 10 | 11 | 14 | 19 | 23 | 33 | 39 | 40 | 47 | 51 | 53 | 54 | 57 | 60 | 64 | 66 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 34 | 46 | 53 | 55 | 57 | 58 | 65 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 53, 57
- **≥5/6 models**: (4 numbers) 10, 11, 53, 57
- **≥4/6 models**: (14 numbers) 06, 09, 10, 11, 14, 19, 23, 33, 53, 54, 57, 64, 66, 77
- **≥3/6 models**: (21 numbers) 06, 09, 10, 11, 14, 19, 20, 23, 26, 33, 39, 40, 47, 51, 53, 54, 57, 60, 64, 66, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 57 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 11 | 5/6 █████ |
| 10 | 5/6 █████ |
| 06 | 4/6 ████ |
| 09 | 4/6 ████ |
| 64 | 4/6 ████ |
| 77 | 4/6 ████ |
| 23 | 4/6 ████ |
| 33 | 4/6 ████ |
| 54 | 4/6 ████ |
| 14 | 4/6 ████ |
| 66 | 4/6 ████ |
| 19 | 4/6 ████ |
| 40 | 3/6 ███ |
| 20 | 3/6 ███ |
| 47 | 3/6 ███ |
| 60 | 3/6 ███ |
| 51 | 3/6 ███ |
| 39 | 3/6 ███ |
| 26 | 3/6 ███ |
| 31 | 2/6 ██ |
| 08 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 02 | 2/6 ██ |
| 16 | 2/6 ██ |
| 01 | 2/6 ██ |
| 80 | 2/6 ██ |
| 58 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
