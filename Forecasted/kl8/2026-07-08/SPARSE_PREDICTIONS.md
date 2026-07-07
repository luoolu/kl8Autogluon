# KL8 Sparse Statistical Predictions — 2026-07-08

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1999 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 11 | 16 | 20 | 21 | 26 | 27 | 30 | 33 | 35 | 38 | 39 | 44 | 46 | 49 | 54 | 56 | 61 | 76 | 77 |
| **Theta_s20** | 08 | 11 | 16 | 20 | 21 | 26 | 27 | 30 | 33 | 35 | 38 | 39 | 44 | 46 | 49 | 54 | 56 | 61 | 76 | 77 |
| **Theta_s40** | 02 | 08 | 11 | 12 | 16 | 20 | 21 | 26 | 27 | 30 | 33 | 35 | 38 | 39 | 44 | 49 | 54 | 61 | 76 | 77 |
| **ETS_s20** | 08 | 11 | 16 | 20 | 21 | 26 | 27 | 30 | 33 | 35 | 38 | 39 | 44 | 46 | 49 | 54 | 56 | 61 | 76 | 77 |
| **NPTS_s20** | 02 | 11 | 12 | 13 | 14 | 20 | 26 | 27 | 33 | 34 | 35 | 38 | 41 | 46 | 52 | 53 | 64 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 11 | 13 | 14 | 20 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 50 | 53 | 57 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (6 numbers) 11, 20, 26, 27, 33, 35
- **≥5/6 models**: (8 numbers) 11, 20, 26, 27, 33, 35, 38, 46
- **≥4/6 models**: (18 numbers) 11, 16, 20, 21, 26, 27, 30, 33, 35, 38, 39, 44, 46, 49, 54, 61, 76, 77
- **≥3/6 models**: (21 numbers) 02, 08, 11, 16, 20, 21, 26, 27, 30, 33, 35, 38, 39, 44, 46, 49, 54, 56, 61, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 20 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 26 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 46 | 5/6 █████ |
| 38 | 5/6 █████ |
| 54 | 4/6 ████ |
| 61 | 4/6 ████ |
| 39 | 4/6 ████ |
| 16 | 4/6 ████ |
| 44 | 4/6 ████ |
| 30 | 4/6 ████ |
| 77 | 4/6 ████ |
| 76 | 4/6 ████ |
| 49 | 4/6 ████ |
| 21 | 4/6 ████ |
| 56 | 3/6 ███ |
| 08 | 3/6 ███ |
| 02 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 68 | 2/6 ██ |
| 34 | 2/6 ██ |
| 41 | 2/6 ██ |
| 73 | 2/6 ██ |
| 53 | 2/6 ██ |
| 13 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
