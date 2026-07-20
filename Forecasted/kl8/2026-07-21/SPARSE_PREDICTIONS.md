# KL8 Sparse Statistical Predictions — 2026-07-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2012 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 06 | 11 | 12 | 13 | 15 | 23 | 32 | 42 | 45 | 46 | 53 | 55 | 59 | 67 | 69 | 71 | 73 | 75 |
| **Theta_s20** | 01 | 02 | 06 | 11 | 12 | 15 | 23 | 27 | 30 | 32 | 33 | 42 | 45 | 55 | 59 | 61 | 67 | 69 | 73 | 80 |
| **Theta_s40** | 01 | 02 | 06 | 11 | 12 | 23 | 27 | 30 | 32 | 33 | 39 | 42 | 44 | 45 | 55 | 59 | 61 | 69 | 73 | 77 |
| **ETS_s20** | 01 | 02 | 06 | 11 | 12 | 15 | 23 | 27 | 30 | 32 | 33 | 42 | 45 | 55 | 59 | 61 | 67 | 69 | 73 | 80 |
| **NPTS_s20** | 02 | 07 | 09 | 11 | 12 | 14 | 21 | 25 | 33 | 34 | 35 | 50 | 52 | 53 | 62 | 68 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 46 | 50 | 53 | 62 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 11, 69, 73
- **≥5/6 models**: (6 numbers) 02, 11, 12, 33, 69, 73
- **≥4/6 models**: (15 numbers) 01, 02, 06, 11, 12, 23, 32, 33, 42, 45, 55, 59, 69, 73, 80
- **≥3/6 models**: (22 numbers) 01, 02, 06, 11, 12, 15, 23, 27, 30, 32, 33, 42, 45, 53, 55, 59, 61, 67, 69, 71, 73, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 69 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 12 | 5/6 █████ |
| 33 | 5/6 █████ |
| 42 | 4/6 ████ |
| 23 | 4/6 ████ |
| 32 | 4/6 ████ |
| 45 | 4/6 ████ |
| 01 | 4/6 ████ |
| 55 | 4/6 ████ |
| 06 | 4/6 ████ |
| 59 | 4/6 ████ |
| 80 | 4/6 ████ |
| 71 | 3/6 ███ |
| 53 | 3/6 ███ |
| 67 | 3/6 ███ |
| 15 | 3/6 ███ |
| 27 | 3/6 ███ |
| 30 | 3/6 ███ |
| 61 | 3/6 ███ |
| 46 | 2/6 ██ |
| 14 | 2/6 ██ |
| 34 | 2/6 ██ |
| 21 | 2/6 ██ |
| 68 | 2/6 ██ |
| 62 | 2/6 ██ |
| 35 | 2/6 ██ |
| 25 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
