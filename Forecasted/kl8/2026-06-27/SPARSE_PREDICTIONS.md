# KL8 Sparse Statistical Predictions — 2026-06-27

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1988 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 08 | 12 | 13 | 16 | 17 | 24 | 28 | 30 | 33 | 35 | 40 | 50 | 61 | 66 | 71 | 73 | 74 | 76 |
| **Theta_s20** | 01 | 02 | 08 | 12 | 13 | 16 | 17 | 30 | 33 | 35 | 38 | 39 | 49 | 50 | 58 | 66 | 69 | 71 | 74 | 76 |
| **Theta_s40** | 01 | 02 | 12 | 14 | 17 | 18 | 30 | 35 | 38 | 39 | 49 | 50 | 54 | 57 | 60 | 66 | 69 | 71 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 08 | 12 | 13 | 16 | 17 | 30 | 33 | 35 | 38 | 39 | 49 | 50 | 58 | 66 | 69 | 71 | 74 | 76 |
| **NPTS_s20** | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 28 | 33 | 35 | 46 | 53 | 54 | 57 | 58 | 68 | 71 | 73 | 74 | 76 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 58 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 35, 71
- **≥5/6 models**: (8 numbers) 01, 02, 13, 33, 35, 71, 74, 76
- **≥4/6 models**: (14 numbers) 01, 02, 12, 13, 17, 30, 33, 35, 50, 58, 66, 71, 74, 76
- **≥3/6 models**: (23 numbers) 01, 02, 08, 12, 13, 16, 17, 30, 33, 35, 38, 39, 49, 50, 54, 57, 58, 66, 69, 71, 73, 74, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 35 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 01 | 5/6 █████ |
| 74 | 5/6 █████ |
| 76 | 5/6 █████ |
| 13 | 5/6 █████ |
| 33 | 5/6 █████ |
| 17 | 4/6 ████ |
| 12 | 4/6 ████ |
| 30 | 4/6 ████ |
| 66 | 4/6 ████ |
| 50 | 4/6 ████ |
| 58 | 4/6 ████ |
| 16 | 3/6 ███ |
| 08 | 3/6 ███ |
| 73 | 3/6 ███ |
| 39 | 3/6 ███ |
| 69 | 3/6 ███ |
| 49 | 3/6 ███ |
| 38 | 3/6 ███ |
| 57 | 3/6 ███ |
| 54 | 3/6 ███ |
| 28 | 2/6 ██ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 27 | 2/6 ██ |
| 11 | 2/6 ██ |
| 10 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
