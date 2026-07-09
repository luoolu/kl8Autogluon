# KL8 Sparse Statistical Predictions — 2026-07-10

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2001 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 05 | 12 | 15 | 19 | 27 | 33 | 36 | 37 | 49 | 53 | 54 | 56 | 59 | 61 | 62 | 64 | 72 | 73 | 77 |
| **Theta_s20** | 01 | 05 | 12 | 16 | 19 | 20 | 27 | 30 | 33 | 37 | 39 | 49 | 54 | 56 | 59 | 61 | 62 | 72 | 73 | 77 |
| **Theta_s40** | 01 | 02 | 12 | 16 | 19 | 27 | 30 | 33 | 37 | 38 | 39 | 44 | 49 | 54 | 56 | 61 | 62 | 72 | 73 | 77 |
| **ETS_s20** | 01 | 05 | 12 | 16 | 19 | 20 | 27 | 30 | 33 | 37 | 39 | 49 | 54 | 56 | 59 | 61 | 62 | 72 | 73 | 77 |
| **NPTS_s20** | 02 | 11 | 12 | 14 | 20 | 25 | 26 | 27 | 33 | 35 | 41 | 45 | 46 | 52 | 53 | 62 | 63 | 64 | 68 | 71 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 37 | 41 | 46 | 53 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 12, 27, 33
- **≥5/6 models**: (6 numbers) 12, 27, 33, 37, 62, 73
- **≥4/6 models**: (15 numbers) 01, 12, 19, 20, 27, 33, 37, 49, 54, 56, 61, 62, 72, 73, 77
- **≥3/6 models**: (22 numbers) 01, 02, 05, 12, 16, 19, 20, 27, 30, 33, 37, 39, 49, 53, 54, 56, 59, 61, 62, 72, 73, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 62 | 5/6 █████ |
| 37 | 5/6 █████ |
| 72 | 4/6 ████ |
| 19 | 4/6 ████ |
| 77 | 4/6 ████ |
| 56 | 4/6 ████ |
| 49 | 4/6 ████ |
| 01 | 4/6 ████ |
| 54 | 4/6 ████ |
| 61 | 4/6 ████ |
| 20 | 4/6 ████ |
| 59 | 3/6 ███ |
| 53 | 3/6 ███ |
| 05 | 3/6 ███ |
| 39 | 3/6 ███ |
| 16 | 3/6 ███ |
| 30 | 3/6 ███ |
| 02 | 3/6 ███ |
| 64 | 2/6 ██ |
| 11 | 2/6 ██ |
| 68 | 2/6 ██ |
| 35 | 2/6 ██ |
| 71 | 2/6 ██ |
| 46 | 2/6 ██ |
| 41 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
