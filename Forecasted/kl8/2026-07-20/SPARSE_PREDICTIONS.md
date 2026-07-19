# KL8 Sparse Statistical Predictions — 2026-07-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2011 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 03 | 11 | 12 | 18 | 23 | 27 | 30 | 32 | 42 | 44 | 45 | 55 | 57 | 59 | 61 | 67 | 69 | 80 |
| **Theta_s20** | 01 | 06 | 11 | 12 | 18 | 23 | 27 | 30 | 33 | 39 | 42 | 44 | 45 | 55 | 57 | 59 | 61 | 67 | 69 | 80 |
| **Theta_s40** | 01 | 02 | 11 | 12 | 18 | 23 | 27 | 30 | 33 | 38 | 39 | 42 | 44 | 57 | 59 | 61 | 62 | 69 | 73 | 80 |
| **ETS_s20** | 01 | 06 | 11 | 12 | 18 | 23 | 27 | 30 | 33 | 39 | 42 | 44 | 45 | 55 | 57 | 59 | 61 | 67 | 69 | 80 |
| **NPTS_s20** | 02 | 07 | 09 | 11 | 12 | 14 | 21 | 25 | 33 | 34 | 35 | 45 | 46 | 50 | 52 | 53 | 62 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 11 | 12 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 46 | 50 | 52 | 53 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 11, 12
- **≥5/6 models**: (5 numbers) 11, 12, 33, 69, 80
- **≥4/6 models**: (17 numbers) 01, 02, 11, 12, 18, 23, 27, 30, 33, 42, 44, 45, 57, 59, 61, 69, 80
- **≥3/6 models**: (21 numbers) 01, 02, 11, 12, 18, 23, 27, 30, 33, 39, 42, 44, 45, 55, 57, 59, 61, 67, 69, 73, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 69 | 5/6 █████ |
| 80 | 5/6 █████ |
| 33 | 5/6 █████ |
| 42 | 4/6 ████ |
| 59 | 4/6 ████ |
| 23 | 4/6 ████ |
| 27 | 4/6 ████ |
| 44 | 4/6 ████ |
| 61 | 4/6 ████ |
| 45 | 4/6 ████ |
| 30 | 4/6 ████ |
| 18 | 4/6 ████ |
| 01 | 4/6 ████ |
| 57 | 4/6 ████ |
| 02 | 4/6 ████ |
| 67 | 3/6 ███ |
| 55 | 3/6 ███ |
| 39 | 3/6 ███ |
| 73 | 3/6 ███ |
| 06 | 2/6 ██ |
| 62 | 2/6 ██ |
| 14 | 2/6 ██ |
| 53 | 2/6 ██ |
| 68 | 2/6 ██ |
| 34 | 2/6 ██ |
| 21 | 2/6 ██ |
| 25 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
