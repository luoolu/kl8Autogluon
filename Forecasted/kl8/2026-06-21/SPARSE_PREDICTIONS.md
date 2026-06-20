# KL8 Sparse Statistical Predictions — 2026-06-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1982 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 12 | 23 | 35 | 38 | 39 | 44 | 47 | 49 | 50 | 51 | 56 | 57 | 58 | 60 | 62 | 69 | 76 | 77 |
| **Theta_s20** | 02 | 04 | 12 | 17 | 18 | 23 | 35 | 38 | 39 | 44 | 47 | 49 | 50 | 51 | 58 | 60 | 62 | 66 | 69 | 77 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 27 | 38 | 39 | 44 | 47 | 49 | 50 | 57 | 60 | 66 | 69 | 77 |
| **ETS_s20** | 02 | 04 | 12 | 17 | 18 | 23 | 35 | 38 | 39 | 44 | 47 | 49 | 50 | 51 | 58 | 60 | 62 | 66 | 69 | 77 |
| **NPTS_s20** | 01 | 02 | 05 | 07 | 10 | 13 | 20 | 26 | 27 | 33 | 35 | 37 | 48 | 53 | 54 | 57 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 58 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 02
- **≥5/6 models**: (3 numbers) 02, 35, 69
- **≥4/6 models**: (15 numbers) 02, 12, 23, 35, 38, 39, 44, 47, 49, 50, 57, 58, 60, 69, 77
- **≥3/6 models**: (24 numbers) 02, 04, 07, 10, 12, 17, 18, 23, 27, 35, 38, 39, 44, 47, 49, 50, 51, 57, 58, 60, 62, 66, 69, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 69 | 5/6 █████ |
| 35 | 5/6 █████ |
| 49 | 4/6 ████ |
| 60 | 4/6 ████ |
| 44 | 4/6 ████ |
| 23 | 4/6 ████ |
| 39 | 4/6 ████ |
| 38 | 4/6 ████ |
| 58 | 4/6 ████ |
| 77 | 4/6 ████ |
| 12 | 4/6 ████ |
| 50 | 4/6 ████ |
| 47 | 4/6 ████ |
| 57 | 4/6 ████ |
| 51 | 3/6 ███ |
| 62 | 3/6 ███ |
| 04 | 3/6 ███ |
| 18 | 3/6 ███ |
| 17 | 3/6 ███ |
| 66 | 3/6 ███ |
| 27 | 3/6 ███ |
| 10 | 3/6 ███ |
| 07 | 3/6 ███ |
| 71 | 2/6 ██ |
| 33 | 2/6 ██ |
| 73 | 2/6 ██ |
| 20 | 2/6 ██ |
| 80 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
