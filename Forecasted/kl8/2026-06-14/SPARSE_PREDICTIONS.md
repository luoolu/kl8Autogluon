# KL8 Sparse Statistical Predictions — 2026-06-14

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1975 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 10 | 12 | 13 | 17 | 18 | 23 | 35 | 37 | 38 | 41 | 44 | 47 | 54 | 58 | 59 | 62 | 66 | 77 | 78 |
| **Theta_s20** | 07 | 10 | 12 | 17 | 18 | 23 | 24 | 37 | 38 | 41 | 44 | 47 | 50 | 54 | 59 | 62 | 66 | 75 | 77 | 78 |
| **Theta_s40** | 02 | 07 | 10 | 12 | 17 | 18 | 23 | 33 | 37 | 38 | 47 | 50 | 53 | 54 | 57 | 60 | 66 | 75 | 77 | 78 |
| **ETS_s20** | 07 | 10 | 12 | 17 | 18 | 23 | 24 | 37 | 38 | 41 | 44 | 47 | 50 | 54 | 59 | 62 | 66 | 75 | 77 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 45 | 50 | 53 | 57 | 65 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 07, 10
- **≥5/6 models**: (2 numbers) 07, 10
- **≥4/6 models**: (14 numbers) 07, 10, 12, 17, 18, 23, 37, 38, 47, 50, 54, 66, 77, 78
- **≥3/6 models**: (25 numbers) 02, 07, 10, 12, 13, 17, 18, 23, 33, 35, 37, 38, 41, 44, 47, 50, 53, 54, 57, 59, 62, 66, 75, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 07 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 77 | 4/6 ████ |
| 12 | 4/6 ████ |
| 17 | 4/6 ████ |
| 37 | 4/6 ████ |
| 38 | 4/6 ████ |
| 18 | 4/6 ████ |
| 47 | 4/6 ████ |
| 78 | 4/6 ████ |
| 54 | 4/6 ████ |
| 66 | 4/6 ████ |
| 23 | 4/6 ████ |
| 50 | 4/6 ████ |
| 59 | 3/6 ███ |
| 44 | 3/6 ███ |
| 62 | 3/6 ███ |
| 41 | 3/6 ███ |
| 13 | 3/6 ███ |
| 35 | 3/6 ███ |
| 75 | 3/6 ███ |
| 53 | 3/6 ███ |
| 33 | 3/6 ███ |
| 57 | 3/6 ███ |
| 02 | 3/6 ███ |
| 24 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 01 | 2/6 ██ |
| 80 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
