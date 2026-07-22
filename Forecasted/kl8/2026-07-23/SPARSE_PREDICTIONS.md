# KL8 Sparse Statistical Predictions — 2026-07-23

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2014 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 07 | 12 | 15 | 18 | 23 | 27 | 30 | 32 | 37 | 42 | 46 | 51 | 61 | 62 | 69 | 71 | 73 | 75 | 78 |
| **Theta_s20** | 01 | 03 | 06 | 10 | 12 | 15 | 18 | 23 | 27 | 30 | 32 | 42 | 45 | 46 | 61 | 62 | 69 | 71 | 73 | 75 |
| **Theta_s40** | 01 | 02 | 06 | 11 | 12 | 15 | 18 | 23 | 27 | 30 | 32 | 33 | 42 | 45 | 61 | 62 | 69 | 71 | 73 | 75 |
| **ETS_s20** | 01 | 03 | 06 | 10 | 12 | 15 | 18 | 23 | 27 | 30 | 32 | 42 | 45 | 46 | 61 | 62 | 69 | 71 | 73 | 75 |
| **NPTS_s20** | 02 | 07 | 11 | 14 | 20 | 21 | 25 | 26 | 33 | 34 | 35 | 52 | 53 | 58 | 62 | 68 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 11 | 14 | 20 | 21 | 25 | 26 | 33 | 34 | 35 | 46 | 52 | 53 | 62 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 62, 69, 71, 73
- **≥5/6 models**: (4 numbers) 62, 69, 71, 73
- **≥4/6 models**: (15 numbers) 12, 15, 18, 23, 27, 30, 32, 42, 46, 61, 62, 69, 71, 73, 75
- **≥3/6 models**: (23 numbers) 01, 02, 03, 06, 07, 11, 12, 15, 18, 23, 27, 30, 32, 33, 42, 45, 46, 61, 62, 69, 71, 73, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 62 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 69 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 15 | 4/6 ████ |
| 42 | 4/6 ████ |
| 75 | 4/6 ████ |
| 32 | 4/6 ████ |
| 46 | 4/6 ████ |
| 61 | 4/6 ████ |
| 30 | 4/6 ████ |
| 12 | 4/6 ████ |
| 27 | 4/6 ████ |
| 23 | 4/6 ████ |
| 18 | 4/6 ████ |
| 03 | 3/6 ███ |
| 07 | 3/6 ███ |
| 01 | 3/6 ███ |
| 45 | 3/6 ███ |
| 06 | 3/6 ███ |
| 33 | 3/6 ███ |
| 11 | 3/6 ███ |
| 02 | 3/6 ███ |
| 10 | 2/6 ██ |
| 68 | 2/6 ██ |
| 14 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 21 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
