# KL8 Sparse Statistical Predictions — 2026-08-23

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2045 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 05 | 06 | 18 | 19 | 20 | 21 | 22 | 24 | 25 | 27 | 28 | 33 | 34 | 35 | 36 | 49 | 51 | 67 |
| **Theta_s20** | 02 | 03 | 05 | 10 | 18 | 19 | 20 | 21 | 22 | 24 | 25 | 28 | 29 | 33 | 34 | 35 | 36 | 51 | 67 | 78 |
| **Theta_s40** | 02 | 03 | 05 | 07 | 10 | 12 | 18 | 19 | 20 | 21 | 22 | 24 | 28 | 29 | 33 | 35 | 42 | 45 | 51 | 78 |
| **ETS_s20** | 02 | 03 | 05 | 10 | 18 | 19 | 20 | 21 | 22 | 24 | 25 | 28 | 29 | 33 | 34 | 35 | 36 | 51 | 67 | 78 |
| **NPTS_s20** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 61 | 63 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 32 | 34 | 46 | 50 | 53 | 54 | 56 | 63 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 05, 21
- **≥5/6 models**: (4 numbers) 02, 05, 21, 34
- **≥4/6 models**: (14 numbers) 02, 03, 05, 18, 19, 20, 21, 22, 24, 28, 33, 34, 35, 51
- **≥3/6 models**: (22 numbers) 02, 03, 05, 10, 12, 18, 19, 20, 21, 22, 24, 25, 27, 28, 29, 33, 34, 35, 36, 51, 67, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 05 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 34 | 5/6 █████ |
| 03 | 4/6 ████ |
| 35 | 4/6 ████ |
| 51 | 4/6 ████ |
| 28 | 4/6 ████ |
| 22 | 4/6 ████ |
| 19 | 4/6 ████ |
| 24 | 4/6 ████ |
| 33 | 4/6 ████ |
| 20 | 4/6 ████ |
| 18 | 4/6 ████ |
| 36 | 3/6 ███ |
| 25 | 3/6 ███ |
| 27 | 3/6 ███ |
| 67 | 3/6 ███ |
| 78 | 3/6 ███ |
| 29 | 3/6 ███ |
| 10 | 3/6 ███ |
| 12 | 3/6 ███ |
| 07 | 2/6 ██ |
| 14 | 2/6 ██ |
| 56 | 2/6 ██ |
| 50 | 2/6 ██ |
| 46 | 2/6 ██ |
| 73 | 2/6 ██ |
| 53 | 2/6 ██ |
| 32 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
