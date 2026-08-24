# KL8 Sparse Statistical Predictions — 2026-08-25

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2047 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 07 | 10 | 15 | 16 | 20 | 21 | 25 | 34 | 35 | 36 | 41 | 43 | 45 | 46 | 47 | 50 | 51 | 53 | 76 |
| **Theta_s20** | 03 | 05 | 07 | 10 | 15 | 18 | 20 | 21 | 24 | 25 | 28 | 34 | 35 | 36 | 41 | 43 | 45 | 47 | 51 | 76 |
| **Theta_s40** | 02 | 03 | 07 | 10 | 12 | 15 | 18 | 19 | 20 | 21 | 24 | 25 | 28 | 32 | 35 | 36 | 37 | 45 | 47 | 51 |
| **ETS_s20** | 03 | 05 | 07 | 10 | 15 | 18 | 20 | 21 | 24 | 25 | 28 | 34 | 35 | 36 | 41 | 43 | 45 | 47 | 51 | 76 |
| **NPTS_s20** | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 15, 21
- **≥5/6 models**: (5 numbers) 07, 15, 21, 34, 41
- **≥4/6 models**: (16 numbers) 03, 05, 07, 10, 15, 20, 21, 25, 28, 34, 35, 36, 41, 45, 47, 51
- **≥3/6 models**: (26 numbers) 02, 03, 05, 07, 10, 12, 15, 18, 20, 21, 24, 25, 28, 32, 34, 35, 36, 41, 43, 45, 46, 47, 50, 51, 53, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 15 | 6/6 ██████ |
| 34 | 5/6 █████ |
| 41 | 5/6 █████ |
| 07 | 5/6 █████ |
| 20 | 4/6 ████ |
| 03 | 4/6 ████ |
| 36 | 4/6 ████ |
| 47 | 4/6 ████ |
| 25 | 4/6 ████ |
| 35 | 4/6 ████ |
| 45 | 4/6 ████ |
| 10 | 4/6 ████ |
| 51 | 4/6 ████ |
| 28 | 4/6 ████ |
| 05 | 4/6 ████ |
| 43 | 3/6 ███ |
| 76 | 3/6 ███ |
| 53 | 3/6 ███ |
| 46 | 3/6 ███ |
| 50 | 3/6 ███ |
| 24 | 3/6 ███ |
| 18 | 3/6 ███ |
| 12 | 3/6 ███ |
| 02 | 3/6 ███ |
| 32 | 3/6 ███ |
| 56 | 2/6 ██ |
| 27 | 2/6 ██ |
| 14 | 2/6 ██ |
| 73 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
