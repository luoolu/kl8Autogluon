# KL8 Sparse Statistical Predictions — 2026-08-24

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2046 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 07 | 19 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 34 | 35 | 36 | 41 | 43 | 51 | 60 | 68 | 76 |
| **Theta_s20** | 02 | 03 | 05 | 07 | 12 | 18 | 19 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 35 | 36 | 41 | 51 | 60 | 76 |
| **Theta_s40** | 02 | 03 | 05 | 07 | 10 | 12 | 18 | 19 | 20 | 21 | 24 | 25 | 28 | 32 | 33 | 35 | 41 | 45 | 51 | 76 |
| **ETS_s20** | 02 | 03 | 05 | 07 | 12 | 18 | 19 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 35 | 36 | 41 | 51 | 60 | 76 |
| **NPTS_s20** | 02 | 05 | 07 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 61 | 64 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 50 | 53 | 56 | 61 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 05, 07, 21, 41
- **≥5/6 models**: (7 numbers) 02, 05, 07, 12, 21, 35, 41
- **≥4/6 models**: (16 numbers) 02, 03, 05, 07, 12, 19, 20, 21, 24, 25, 28, 33, 35, 41, 51, 76
- **≥3/6 models**: (22 numbers) 02, 03, 05, 07, 12, 18, 19, 20, 21, 22, 24, 25, 28, 32, 33, 34, 35, 36, 41, 51, 60, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 07 | 6/6 ██████ |
| 05 | 6/6 ██████ |
| 35 | 5/6 █████ |
| 12 | 5/6 █████ |
| 02 | 5/6 █████ |
| 03 | 4/6 ████ |
| 20 | 4/6 ████ |
| 25 | 4/6 ████ |
| 51 | 4/6 ████ |
| 76 | 4/6 ████ |
| 28 | 4/6 ████ |
| 19 | 4/6 ████ |
| 24 | 4/6 ████ |
| 33 | 4/6 ████ |
| 22 | 3/6 ███ |
| 36 | 3/6 ███ |
| 60 | 3/6 ███ |
| 34 | 3/6 ███ |
| 18 | 3/6 ███ |
| 32 | 3/6 ███ |
| 56 | 2/6 ██ |
| 14 | 2/6 ██ |
| 27 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 73 | 2/6 ██ |
| 50 | 2/6 ██ |
| 61 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
