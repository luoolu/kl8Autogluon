# KL8 Sparse Statistical Predictions — 2026-06-23

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1984 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 08 | 11 | 14 | 18 | 28 | 35 | 37 | 39 | 49 | 50 | 56 | 57 | 58 | 60 | 69 | 70 | 71 | 73 | 76 |
| **Theta_s20** | 02 | 08 | 11 | 12 | 18 | 23 | 35 | 37 | 38 | 39 | 44 | 49 | 50 | 57 | 58 | 60 | 69 | 71 | 76 | 77 |
| **Theta_s40** | 02 | 11 | 12 | 14 | 18 | 23 | 30 | 37 | 38 | 39 | 44 | 49 | 50 | 54 | 57 | 58 | 60 | 69 | 71 | 77 |
| **ETS_s20** | 02 | 08 | 11 | 12 | 18 | 23 | 35 | 37 | 38 | 39 | 44 | 49 | 50 | 57 | 58 | 60 | 69 | 71 | 76 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 15 | 20 | 26 | 27 | 32 | 33 | 35 | 53 | 54 | 57 | 63 | 71 | 72 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 71 | 72 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 11, 57, 71
- **≥5/6 models**: (5 numbers) 02, 11, 35, 57, 71
- **≥4/6 models**: (13 numbers) 02, 11, 18, 35, 37, 39, 49, 50, 57, 58, 60, 69, 71
- **≥3/6 models**: (22 numbers) 02, 08, 11, 12, 18, 23, 35, 37, 38, 39, 44, 49, 50, 54, 57, 58, 60, 69, 71, 73, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 71 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 35 | 5/6 █████ |
| 69 | 4/6 ████ |
| 18 | 4/6 ████ |
| 37 | 4/6 ████ |
| 58 | 4/6 ████ |
| 39 | 4/6 ████ |
| 50 | 4/6 ████ |
| 49 | 4/6 ████ |
| 60 | 4/6 ████ |
| 08 | 3/6 ███ |
| 73 | 3/6 ███ |
| 76 | 3/6 ███ |
| 77 | 3/6 ███ |
| 38 | 3/6 ███ |
| 12 | 3/6 ███ |
| 23 | 3/6 ███ |
| 44 | 3/6 ███ |
| 54 | 3/6 ███ |
| 14 | 2/6 ██ |
| 20 | 2/6 ██ |
| 53 | 2/6 ██ |
| 27 | 2/6 ██ |
| 10 | 2/6 ██ |
| 33 | 2/6 ██ |
| 80 | 2/6 ██ |
| 01 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
