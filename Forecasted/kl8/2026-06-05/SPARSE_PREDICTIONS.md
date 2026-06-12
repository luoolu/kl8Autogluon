# KL8 Sparse Statistical Predictions — 2026-06-05

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1966 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 14 | 24 | 27 | 30 | 33 | 38 | 50 | 52 | 53 | 60 | 63 | 64 | 65 | 69 | 72 | 74 | 75 | 77 |
| **Theta_s20** | 02 | 04 | 11 | 14 | 19 | 24 | 30 | 33 | 38 | 39 | 50 | 52 | 53 | 57 | 60 | 63 | 64 | 66 | 75 | 77 |
| **Theta_s40** | 02 | 11 | 14 | 19 | 23 | 30 | 33 | 38 | 39 | 50 | 51 | 53 | 57 | 60 | 63 | 64 | 66 | 75 | 76 | 77 |
| **ETS_s20** | 02 | 04 | 11 | 14 | 19 | 24 | 30 | 33 | 38 | 39 | 50 | 52 | 53 | 57 | 60 | 63 | 64 | 66 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 33, 53
- **≥5/6 models**: (5 numbers) 02, 11, 33, 53, 57
- **≥4/6 models**: (14 numbers) 02, 11, 14, 30, 33, 38, 50, 53, 57, 60, 63, 64, 75, 77
- **≥3/6 models**: (23 numbers) 02, 04, 11, 14, 19, 24, 27, 30, 33, 38, 39, 50, 52, 53, 57, 60, 63, 64, 65, 66, 69, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 11 | 5/6 █████ |
| 57 | 5/6 █████ |
| 75 | 4/6 ████ |
| 50 | 4/6 ████ |
| 60 | 4/6 ████ |
| 38 | 4/6 ████ |
| 30 | 4/6 ████ |
| 64 | 4/6 ████ |
| 14 | 4/6 ████ |
| 63 | 4/6 ████ |
| 77 | 4/6 ████ |
| 04 | 3/6 ███ |
| 24 | 3/6 ███ |
| 52 | 3/6 ███ |
| 69 | 3/6 ███ |
| 27 | 3/6 ███ |
| 65 | 3/6 ███ |
| 39 | 3/6 ███ |
| 19 | 3/6 ███ |
| 66 | 3/6 ███ |
| 71 | 2/6 ██ |
| 16 | 2/6 ██ |
| 01 | 2/6 ██ |
| 20 | 2/6 ██ |
| 10 | 2/6 ██ |
| 80 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
