# KL8 Sparse Statistical Predictions — 2026-06-24

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1985 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 04 | 08 | 13 | 18 | 19 | 30 | 35 | 37 | 38 | 39 | 50 | 56 | 58 | 60 | 63 | 69 | 71 | 76 |
| **Theta_s20** | 02 | 04 | 08 | 13 | 18 | 19 | 30 | 37 | 38 | 39 | 49 | 50 | 56 | 58 | 60 | 63 | 69 | 71 | 76 | 77 |
| **Theta_s40** | 02 | 11 | 12 | 17 | 18 | 30 | 37 | 38 | 39 | 49 | 50 | 56 | 57 | 58 | 60 | 63 | 69 | 71 | 76 | 77 |
| **ETS_s20** | 02 | 04 | 08 | 13 | 18 | 19 | 30 | 37 | 38 | 39 | 49 | 50 | 56 | 58 | 60 | 63 | 69 | 71 | 76 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 50 | 53 | 54 | 57 | 58 | 68 | 71 | 73 | 74 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 46 | 50 | 53 | 54 | 57 | 58 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 50, 58, 71
- **≥5/6 models**: (5 numbers) 02, 13, 50, 58, 71
- **≥4/6 models**: (15 numbers) 02, 13, 18, 30, 37, 38, 39, 50, 56, 58, 60, 63, 69, 71, 76
- **≥3/6 models**: (24 numbers) 01, 02, 04, 08, 11, 13, 18, 19, 30, 35, 37, 38, 39, 49, 50, 56, 57, 58, 60, 63, 69, 71, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 58 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 50 | 6/6 ██████ |
| 13 | 5/6 █████ |
| 69 | 4/6 ████ |
| 76 | 4/6 ████ |
| 56 | 4/6 ████ |
| 60 | 4/6 ████ |
| 30 | 4/6 ████ |
| 38 | 4/6 ████ |
| 63 | 4/6 ████ |
| 18 | 4/6 ████ |
| 37 | 4/6 ████ |
| 39 | 4/6 ████ |
| 08 | 3/6 ███ |
| 01 | 3/6 ███ |
| 19 | 3/6 ███ |
| 04 | 3/6 ███ |
| 35 | 3/6 ███ |
| 77 | 3/6 ███ |
| 49 | 3/6 ███ |
| 11 | 3/6 ███ |
| 57 | 3/6 ███ |
| 27 | 2/6 ██ |
| 20 | 2/6 ██ |
| 33 | 2/6 ██ |
| 73 | 2/6 ██ |
| 53 | 2/6 ██ |
| 10 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
