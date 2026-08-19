# KL8 Sparse Statistical Predictions — 2026-08-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2042 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 05 | 10 | 18 | 20 | 21 | 24 | 25 | 28 | 35 | 41 | 48 | 51 | 58 | 59 | 67 | 77 | 79 | 80 |
| **Theta_s20** | 02 | 03 | 05 | 10 | 12 | 18 | 20 | 21 | 24 | 25 | 28 | 35 | 41 | 47 | 51 | 59 | 60 | 67 | 71 | 80 |
| **Theta_s40** | 02 | 03 | 05 | 07 | 10 | 12 | 14 | 18 | 20 | 21 | 24 | 29 | 35 | 37 | 41 | 45 | 51 | 59 | 71 | 80 |
| **ETS_s20** | 02 | 03 | 05 | 10 | 12 | 18 | 20 | 21 | 24 | 25 | 28 | 35 | 41 | 47 | 51 | 59 | 60 | 67 | 71 | 80 |
| **NPTS_s20** | 02 | 05 | 12 | 13 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 46 | 50 | 56 | 61 | 63 | 64 | 69 | 71 | 74 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 35 | 46 | 50 | 56 | 61 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 05, 21
- **≥5/6 models**: (7 numbers) 02, 05, 12, 21, 28, 35, 71
- **≥4/6 models**: (16 numbers) 02, 03, 05, 10, 12, 18, 20, 21, 24, 28, 35, 41, 51, 59, 71, 80
- **≥3/6 models**: (19 numbers) 02, 03, 05, 10, 12, 14, 18, 20, 21, 24, 25, 28, 35, 41, 51, 59, 67, 71, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 05 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 35 | 5/6 █████ |
| 28 | 5/6 █████ |
| 12 | 5/6 █████ |
| 71 | 5/6 █████ |
| 41 | 4/6 ████ |
| 24 | 4/6 ████ |
| 03 | 4/6 ████ |
| 10 | 4/6 ████ |
| 51 | 4/6 ████ |
| 18 | 4/6 ████ |
| 20 | 4/6 ████ |
| 80 | 4/6 ████ |
| 59 | 4/6 ████ |
| 25 | 3/6 ███ |
| 67 | 3/6 ███ |
| 14 | 3/6 ███ |
| 60 | 2/6 ██ |
| 47 | 2/6 ██ |
| 07 | 2/6 ██ |
| 27 | 2/6 ██ |
| 46 | 2/6 ██ |
| 56 | 2/6 ██ |
| 63 | 2/6 ██ |
| 50 | 2/6 ██ |
| 61 | 2/6 ██ |
| 32 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
