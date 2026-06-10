# KL8 Sparse Statistical Predictions — 2026-06-11

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1972 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 04 | 07 | 10 | 12 | 23 | 24 | 30 | 37 | 38 | 41 | 52 | 54 | 62 | 70 | 74 | 77 | 78 | 79 |
| **Theta_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 23 | 24 | 27 | 30 | 38 | 50 | 52 | 54 | 70 | 74 | 75 | 77 | 78 |
| **Theta_s40** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 23 | 24 | 30 | 33 | 38 | 39 | 50 | 52 | 53 | 54 | 57 | 75 | 77 |
| **ETS_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 23 | 24 | 27 | 30 | 38 | 50 | 52 | 54 | 70 | 74 | 75 | 77 | 78 |
| **NPTS_s20** | 01 | 02 | 08 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 33 | 35 | 41 | 53 | 57 | 65 | 71 | 76 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 02, 10
- **≥5/6 models**: (4 numbers) 02, 07, 10, 11
- **≥4/6 models**: (14 numbers) 02, 04, 07, 10, 11, 12, 23, 24, 27, 30, 38, 52, 54, 77
- **≥3/6 models**: (23 numbers) 02, 04, 07, 10, 11, 12, 14, 23, 24, 27, 30, 33, 38, 50, 52, 53, 54, 57, 70, 74, 75, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 10 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 11 | 5/6 █████ |
| 77 | 4/6 ████ |
| 12 | 4/6 ████ |
| 38 | 4/6 ████ |
| 24 | 4/6 ████ |
| 04 | 4/6 ████ |
| 52 | 4/6 ████ |
| 54 | 4/6 ████ |
| 23 | 4/6 ████ |
| 30 | 4/6 ████ |
| 27 | 4/6 ████ |
| 70 | 3/6 ███ |
| 78 | 3/6 ███ |
| 74 | 3/6 ███ |
| 50 | 3/6 ███ |
| 14 | 3/6 ███ |
| 75 | 3/6 ███ |
| 53 | 3/6 ███ |
| 33 | 3/6 ███ |
| 57 | 3/6 ███ |
| 41 | 2/6 ██ |
| 79 | 2/6 ██ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |
| 65 | 2/6 ██ |
| 20 | 2/6 ██ |
| 80 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
