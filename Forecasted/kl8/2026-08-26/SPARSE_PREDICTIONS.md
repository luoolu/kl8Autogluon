# KL8 Sparse Statistical Predictions — 2026-08-26

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2048 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 09 | 10 | 12 | 15 | 17 | 18 | 20 | 21 | 22 | 28 | 33 | 34 | 36 | 43 | 44 | 47 | 48 | 67 | 73 |
| **Theta_s20** | 03 | 10 | 12 | 15 | 18 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 34 | 35 | 36 | 43 | 47 | 48 | 51 | 67 |
| **Theta_s40** | 02 | 03 | 07 | 10 | 12 | 17 | 18 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 35 | 42 | 45 | 47 | 51 | 67 |
| **ETS_s20** | 03 | 10 | 12 | 15 | 18 | 20 | 21 | 22 | 24 | 25 | 28 | 33 | 34 | 35 | 36 | 43 | 47 | 48 | 51 | 67 |
| **NPTS_s20** | 01 | 02 | 05 | 12 | 14 | 15 | 16 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 53 | 56 | 63 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 53 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 12, 21, 28
- **≥5/6 models**: (6 numbers) 12, 15, 21, 28, 34, 35
- **≥4/6 models**: (14 numbers) 03, 10, 12, 15, 18, 20, 21, 22, 28, 33, 34, 35, 47, 67
- **≥3/6 models**: (22 numbers) 02, 03, 10, 12, 15, 18, 20, 21, 22, 24, 25, 28, 33, 34, 35, 36, 43, 47, 48, 51, 67, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 28 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 34 | 5/6 █████ |
| 15 | 5/6 █████ |
| 35 | 5/6 █████ |
| 47 | 4/6 ████ |
| 20 | 4/6 ████ |
| 10 | 4/6 ████ |
| 03 | 4/6 ████ |
| 22 | 4/6 ████ |
| 33 | 4/6 ████ |
| 18 | 4/6 ████ |
| 67 | 4/6 ████ |
| 48 | 3/6 ███ |
| 36 | 3/6 ███ |
| 43 | 3/6 ███ |
| 73 | 3/6 ███ |
| 51 | 3/6 ███ |
| 25 | 3/6 ███ |
| 24 | 3/6 ███ |
| 02 | 3/6 ███ |
| 17 | 2/6 ██ |
| 56 | 2/6 ██ |
| 27 | 2/6 ██ |
| 41 | 2/6 ██ |
| 14 | 2/6 ██ |
| 05 | 2/6 ██ |
| 50 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
