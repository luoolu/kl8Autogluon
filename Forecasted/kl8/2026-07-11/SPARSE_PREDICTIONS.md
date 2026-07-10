# KL8 Sparse Statistical Predictions — 2026-07-11

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2002 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 10 | 12 | 19 | 27 | 30 | 33 | 35 | 38 | 42 | 49 | 53 | 56 | 59 | 64 | 72 | 73 | 76 | 77 | 79 |
| **Theta_s20** | 05 | 12 | 19 | 27 | 30 | 33 | 35 | 38 | 39 | 42 | 49 | 54 | 56 | 59 | 61 | 64 | 72 | 73 | 76 | 77 |
| **Theta_s40** | 02 | 12 | 16 | 19 | 27 | 30 | 33 | 35 | 38 | 39 | 49 | 54 | 56 | 59 | 61 | 64 | 72 | 73 | 76 | 77 |
| **ETS_s20** | 05 | 12 | 19 | 27 | 30 | 33 | 35 | 38 | 39 | 42 | 49 | 54 | 56 | 59 | 61 | 64 | 72 | 73 | 76 | 77 |
| **NPTS_s20** | 02 | 11 | 12 | 14 | 20 | 21 | 25 | 26 | 27 | 32 | 33 | 34 | 35 | 41 | 46 | 52 | 53 | 62 | 68 | 71 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 53 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 27, 33, 35
- **≥5/6 models**: (5 numbers) 12, 27, 33, 35, 73
- **≥4/6 models**: (15 numbers) 12, 19, 27, 30, 33, 35, 38, 49, 56, 59, 64, 72, 73, 76, 77
- **≥3/6 models**: (22 numbers) 02, 05, 12, 19, 27, 30, 33, 35, 38, 39, 42, 49, 53, 54, 56, 59, 61, 64, 72, 73, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 59 | 4/6 ████ |
| 64 | 4/6 ████ |
| 72 | 4/6 ████ |
| 19 | 4/6 ████ |
| 30 | 4/6 ████ |
| 76 | 4/6 ████ |
| 38 | 4/6 ████ |
| 77 | 4/6 ████ |
| 56 | 4/6 ████ |
| 49 | 4/6 ████ |
| 42 | 3/6 ███ |
| 53 | 3/6 ███ |
| 05 | 3/6 ███ |
| 54 | 3/6 ███ |
| 61 | 3/6 ███ |
| 39 | 3/6 ███ |
| 02 | 3/6 ███ |
| 20 | 2/6 ██ |
| 68 | 2/6 ██ |
| 11 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 14 | 2/6 ██ |
| 41 | 2/6 ██ |
| 26 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
