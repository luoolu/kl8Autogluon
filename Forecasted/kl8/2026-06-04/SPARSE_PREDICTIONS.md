# KL8 Sparse Statistical Predictions — 2026-06-04

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1965 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 04 | 10 | 11 | 14 | 23 | 30 | 34 | 39 | 41 | 50 | 53 | 57 | 63 | 65 | 72 | 75 | 76 | 77 |
| **Theta_s20** | 02 | 10 | 11 | 14 | 23 | 30 | 31 | 39 | 47 | 50 | 51 | 53 | 57 | 60 | 63 | 65 | 72 | 75 | 76 | 77 |
| **Theta_s40** | 02 | 09 | 11 | 14 | 18 | 23 | 26 | 30 | 33 | 38 | 39 | 51 | 53 | 57 | 60 | 63 | 66 | 75 | 76 | 77 |
| **ETS_s20** | 02 | 10 | 11 | 14 | 23 | 30 | 31 | 39 | 47 | 50 | 51 | 53 | 57 | 60 | 63 | 65 | 72 | 75 | 76 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 11, 53, 57
- **≥5/6 models**: (6 numbers) 02, 10, 11, 53, 57, 65
- **≥4/6 models**: (14 numbers) 02, 10, 11, 14, 23, 30, 39, 53, 57, 63, 65, 75, 76, 77
- **≥3/6 models**: (20 numbers) 02, 03, 10, 11, 14, 23, 26, 30, 39, 50, 51, 53, 57, 60, 63, 65, 72, 75, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 65 | 5/6 █████ |
| 10 | 5/6 █████ |
| 30 | 4/6 ████ |
| 14 | 4/6 ████ |
| 75 | 4/6 ████ |
| 63 | 4/6 ████ |
| 77 | 4/6 ████ |
| 39 | 4/6 ████ |
| 76 | 4/6 ████ |
| 23 | 4/6 ████ |
| 72 | 3/6 ███ |
| 03 | 3/6 ███ |
| 50 | 3/6 ███ |
| 60 | 3/6 ███ |
| 51 | 3/6 ███ |
| 26 | 3/6 ███ |
| 47 | 2/6 ██ |
| 31 | 2/6 ██ |
| 33 | 2/6 ██ |
| 27 | 2/6 ██ |
| 01 | 2/6 ██ |
| 71 | 2/6 ██ |
| 16 | 2/6 ██ |
| 80 | 2/6 ██ |
| 20 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
