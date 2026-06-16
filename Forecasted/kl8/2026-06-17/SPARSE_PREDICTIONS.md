# KL8 Sparse Statistical Predictions — 2026-06-17

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1978 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 07 | 10 | 11 | 12 | 17 | 18 | 27 | 38 | 39 | 42 | 44 | 49 | 54 | 58 | 59 | 62 | 71 | 77 |
| **Theta_s20** | 03 | 07 | 10 | 11 | 12 | 17 | 18 | 24 | 27 | 38 | 39 | 44 | 49 | 54 | 59 | 62 | 66 | 71 | 75 | 77 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 14 | 17 | 18 | 19 | 24 | 27 | 38 | 39 | 49 | 54 | 57 | 62 | 66 | 75 | 77 |
| **ETS_s20** | 03 | 07 | 10 | 11 | 12 | 17 | 18 | 24 | 27 | 38 | 39 | 44 | 49 | 54 | 59 | 62 | 66 | 71 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 45 | 50 | 53 | 54 | 57 | 65 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 07, 10, 11, 27
- **≥5/6 models**: (6 numbers) 07, 10, 11, 27, 54, 71
- **≥4/6 models**: (14 numbers) 07, 10, 11, 12, 17, 18, 27, 38, 39, 49, 54, 62, 71, 77
- **≥3/6 models**: (23 numbers) 01, 02, 03, 07, 10, 11, 12, 17, 18, 24, 27, 38, 39, 44, 49, 54, 57, 59, 62, 66, 71, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 07 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 54 | 5/6 █████ |
| 71 | 5/6 █████ |
| 49 | 4/6 ████ |
| 18 | 4/6 ████ |
| 17 | 4/6 ████ |
| 77 | 4/6 ████ |
| 38 | 4/6 ████ |
| 12 | 4/6 ████ |
| 39 | 4/6 ████ |
| 62 | 4/6 ████ |
| 44 | 3/6 ███ |
| 01 | 3/6 ███ |
| 03 | 3/6 ███ |
| 59 | 3/6 ███ |
| 66 | 3/6 ███ |
| 75 | 3/6 ███ |
| 24 | 3/6 ███ |
| 57 | 3/6 ███ |
| 02 | 3/6 ███ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 33 | 2/6 ██ |
| 80 | 2/6 ██ |
| 20 | 2/6 ██ |
| 65 | 2/6 ██ |
| 73 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
