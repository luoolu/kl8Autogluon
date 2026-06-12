# KL8 Sparse Statistical Predictions — 2026-05-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1951 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 10 | 17 | 26 | 28 | 31 | 33 | 38 | 39 | 41 | 43 | 47 | 49 | 52 | 60 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s20** | 10 | 17 | 26 | 28 | 31 | 33 | 36 | 38 | 39 | 41 | 43 | 45 | 47 | 52 | 60 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s40** | 12 | 26 | 31 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 53 | 54 | 57 | 61 | 62 | 63 | 66 | 75 | 76 | 78 |
| **ETS_s20** | 10 | 17 | 26 | 28 | 31 | 33 | 36 | 38 | 39 | 41 | 43 | 45 | 47 | 52 | 60 | 62 | 63 | 66 | 76 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 12 | 13 | 25 | 26 | 27 | 34 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 72 | 80 |
| **NPTS_s40** | 02 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 72 | 80 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 26
- **≥5/6 models**: (1 numbers) 26
- **≥4/6 models**: (11 numbers) 26, 31, 33, 38, 39, 43, 62, 63, 66, 76, 78
- **≥3/6 models**: (24 numbers) 10, 12, 17, 26, 28, 31, 33, 36, 38, 39, 41, 43, 45, 46, 47, 52, 53, 57, 60, 62, 63, 66, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 26 | 6/6 ██████ |
| 43 | 4/6 ████ |
| 39 | 4/6 ████ |
| 33 | 4/6 ████ |
| 62 | 4/6 ████ |
| 76 | 4/6 ████ |
| 78 | 4/6 ████ |
| 38 | 4/6 ████ |
| 66 | 4/6 ████ |
| 63 | 4/6 ████ |
| 31 | 4/6 ████ |
| 28 | 3/6 ███ |
| 60 | 3/6 ███ |
| 41 | 3/6 ███ |
| 10 | 3/6 ███ |
| 52 | 3/6 ███ |
| 47 | 3/6 ███ |
| 17 | 3/6 ███ |
| 45 | 3/6 ███ |
| 36 | 3/6 ███ |
| 57 | 3/6 ███ |
| 46 | 3/6 ███ |
| 53 | 3/6 ███ |
| 12 | 3/6 ███ |
| 27 | 2/6 ██ |
| 65 | 2/6 ██ |
| 02 | 2/6 ██ |
| 68 | 2/6 ██ |
| 69 | 2/6 ██ |
| 80 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
