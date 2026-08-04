# KL8 Sparse Statistical Predictions — 2026-08-05

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2027 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 10 | 17 | 21 | 24 | 27 | 29 | 32 | 36 | 40 | 42 | 44 | 47 | 50 | 51 | 53 | 56 | 59 | 70 | 79 |
| **Theta_s20** | 02 | 04 | 10 | 12 | 17 | 21 | 24 | 27 | 29 | 32 | 40 | 42 | 44 | 51 | 53 | 56 | 59 | 70 | 73 | 79 |
| **Theta_s40** | 02 | 04 | 06 | 10 | 12 | 17 | 27 | 29 | 32 | 39 | 40 | 42 | 44 | 51 | 53 | 56 | 59 | 62 | 73 | 79 |
| **ETS_s20** | 02 | 04 | 10 | 12 | 17 | 21 | 24 | 27 | 29 | 32 | 40 | 42 | 44 | 51 | 53 | 56 | 59 | 70 | 73 | 79 |
| **NPTS_s20** | 02 | 11 | 14 | 15 | 21 | 27 | 32 | 33 | 34 | 41 | 43 | 46 | 52 | 53 | 57 | 61 | 62 | 65 | 68 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 27 | 33 | 34 | 35 | 41 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 53
- **≥5/6 models**: (6 numbers) 02, 21, 27, 32, 53, 73
- **≥4/6 models**: (18 numbers) 02, 04, 10, 12, 17, 21, 27, 29, 32, 40, 42, 44, 51, 53, 56, 59, 73, 79
- **≥3/6 models**: (21 numbers) 02, 04, 10, 12, 17, 21, 24, 27, 29, 32, 40, 42, 44, 51, 53, 56, 59, 62, 70, 73, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 32 | 5/6 █████ |
| 21 | 5/6 █████ |
| 02 | 5/6 █████ |
| 73 | 5/6 █████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 17 | 4/6 ████ |
| 79 | 4/6 ████ |
| 44 | 4/6 ████ |
| 59 | 4/6 ████ |
| 56 | 4/6 ████ |
| 04 | 4/6 ████ |
| 42 | 4/6 ████ |
| 29 | 4/6 ████ |
| 40 | 4/6 ████ |
| 12 | 4/6 ████ |
| 70 | 3/6 ███ |
| 24 | 3/6 ███ |
| 62 | 3/6 ███ |
| 68 | 2/6 ██ |
| 46 | 2/6 ██ |
| 11 | 2/6 ██ |
| 57 | 2/6 ██ |
| 33 | 2/6 ██ |
| 41 | 2/6 ██ |
| 52 | 2/6 ██ |
| 34 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
