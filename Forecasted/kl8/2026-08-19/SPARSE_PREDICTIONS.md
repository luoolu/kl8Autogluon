# KL8 Sparse Statistical Predictions — 2026-08-19

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2041 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 06 | 07 | 10 | 12 | 18 | 20 | 21 | 24 | 25 | 35 | 41 | 43 | 47 | 49 | 51 | 67 | 71 | 80 |
| **Theta_s20** | 02 | 03 | 05 | 07 | 10 | 12 | 14 | 18 | 20 | 21 | 24 | 29 | 35 | 41 | 47 | 51 | 67 | 71 | 78 | 80 |
| **Theta_s40** | 02 | 07 | 10 | 12 | 14 | 18 | 20 | 21 | 24 | 29 | 35 | 37 | 42 | 45 | 47 | 51 | 67 | 71 | 78 | 80 |
| **ETS_s20** | 02 | 03 | 05 | 07 | 10 | 12 | 14 | 18 | 20 | 21 | 24 | 29 | 35 | 41 | 47 | 51 | 67 | 71 | 78 | 80 |
| **NPTS_s20** | 02 | 05 | 12 | 13 | 14 | 15 | 21 | 27 | 28 | 32 | 35 | 39 | 46 | 50 | 56 | 61 | 63 | 64 | 69 | 71 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 35 | 39 | 46 | 50 | 56 | 61 | 63 | 64 | 69 | 71 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 21, 35, 71
- **≥5/6 models**: (8 numbers) 02, 05, 07, 12, 14, 21, 35, 71
- **≥4/6 models**: (16 numbers) 02, 05, 07, 10, 12, 14, 18, 20, 21, 24, 35, 47, 51, 67, 71, 80
- **≥3/6 models**: (20 numbers) 02, 03, 05, 07, 10, 12, 14, 18, 20, 21, 24, 29, 35, 41, 47, 51, 67, 71, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 05 | 5/6 █████ |
| 07 | 5/6 █████ |
| 14 | 5/6 █████ |
| 02 | 5/6 █████ |
| 24 | 4/6 ████ |
| 20 | 4/6 ████ |
| 80 | 4/6 ████ |
| 67 | 4/6 ████ |
| 47 | 4/6 ████ |
| 10 | 4/6 ████ |
| 51 | 4/6 ████ |
| 18 | 4/6 ████ |
| 41 | 3/6 ███ |
| 03 | 3/6 ███ |
| 78 | 3/6 ███ |
| 29 | 3/6 ███ |
| 56 | 2/6 ██ |
| 27 | 2/6 ██ |
| 46 | 2/6 ██ |
| 61 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 63 | 2/6 ██ |
| 28 | 2/6 ██ |
| 50 | 2/6 ██ |
| 15 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
