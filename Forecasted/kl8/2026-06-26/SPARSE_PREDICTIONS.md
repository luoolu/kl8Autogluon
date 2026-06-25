# KL8 Sparse Statistical Predictions — 2026-06-26

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1987 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 08 | 14 | 17 | 30 | 31 | 35 | 39 | 41 | 48 | 50 | 57 | 58 | 61 | 69 | 70 | 71 | 73 | 76 |
| **Theta_s20** | 01 | 02 | 08 | 12 | 14 | 17 | 30 | 35 | 38 | 39 | 49 | 50 | 57 | 58 | 60 | 69 | 70 | 71 | 73 | 76 |
| **Theta_s40** | 02 | 08 | 12 | 14 | 17 | 18 | 30 | 35 | 38 | 39 | 49 | 50 | 57 | 58 | 60 | 66 | 69 | 71 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 08 | 12 | 14 | 17 | 30 | 35 | 38 | 39 | 49 | 50 | 57 | 58 | 60 | 69 | 70 | 71 | 73 | 76 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 35 | 46 | 50 | 53 | 54 | 57 | 68 | 71 | 73 | 74 | 76 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 58 | 68 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 35, 57, 71
- **≥5/6 models**: (9 numbers) 01, 02, 35, 50, 57, 58, 71, 73, 76
- **≥4/6 models**: (15 numbers) 01, 02, 08, 14, 17, 30, 35, 39, 50, 57, 58, 69, 71, 73, 76
- **≥3/6 models**: (20 numbers) 01, 02, 08, 12, 14, 17, 30, 35, 38, 39, 49, 50, 57, 58, 60, 69, 70, 71, 73, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 71 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 76 | 5/6 █████ |
| 50 | 5/6 █████ |
| 73 | 5/6 █████ |
| 01 | 5/6 █████ |
| 58 | 5/6 █████ |
| 30 | 4/6 ████ |
| 08 | 4/6 ████ |
| 39 | 4/6 ████ |
| 69 | 4/6 ████ |
| 17 | 4/6 ████ |
| 14 | 4/6 ████ |
| 70 | 3/6 ███ |
| 49 | 3/6 ███ |
| 38 | 3/6 ███ |
| 12 | 3/6 ███ |
| 60 | 3/6 ███ |
| 20 | 2/6 ██ |
| 53 | 2/6 ██ |
| 27 | 2/6 ██ |
| 13 | 2/6 ██ |
| 11 | 2/6 ██ |
| 10 | 2/6 ██ |
| 68 | 2/6 ██ |
| 46 | 2/6 ██ |
| 54 | 2/6 ██ |
| 07 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
