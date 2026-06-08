# KL8 Sparse Statistical Predictions — 2026-06-09

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1970 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 17 | 30 | 33 | 37 | 38 | 43 | 50 | 62 | 65 | 72 | 74 | 75 | 77 |
| **Theta_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 17 | 23 | 24 | 30 | 33 | 38 | 39 | 43 | 50 | 52 | 54 | 75 | 77 |
| **Theta_s40** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 17 | 23 | 30 | 33 | 38 | 39 | 43 | 50 | 53 | 54 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 17 | 23 | 24 | 30 | 33 | 38 | 39 | 43 | 50 | 52 | 54 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 65 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 10, 11, 33
- **≥5/6 models**: (5 numbers) 02, 07, 10, 11, 33
- **≥4/6 models**: (16 numbers) 02, 04, 07, 10, 11, 12, 14, 17, 30, 33, 38, 43, 50, 54, 75, 77
- **≥3/6 models**: (20 numbers) 02, 04, 07, 10, 11, 12, 14, 17, 23, 30, 33, 38, 39, 43, 50, 53, 54, 65, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 77 | 4/6 ████ |
| 38 | 4/6 ████ |
| 30 | 4/6 ████ |
| 04 | 4/6 ████ |
| 17 | 4/6 ████ |
| 43 | 4/6 ████ |
| 50 | 4/6 ████ |
| 75 | 4/6 ████ |
| 12 | 4/6 ████ |
| 14 | 4/6 ████ |
| 54 | 4/6 ████ |
| 65 | 3/6 ███ |
| 39 | 3/6 ███ |
| 23 | 3/6 ███ |
| 53 | 3/6 ███ |
| 52 | 2/6 ██ |
| 24 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 01 | 2/6 ██ |
| 57 | 2/6 ██ |
| 25 | 2/6 ██ |
| 80 | 2/6 ██ |
| 20 | 2/6 ██ |
| 26 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
