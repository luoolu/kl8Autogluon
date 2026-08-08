# KL8 Sparse Statistical Predictions — 2026-08-09

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2031 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 10 | 11 | 12 | 14 | 15 | 16 | 17 | 21 | 27 | 28 | 32 | 37 | 45 | 47 | 51 | 56 | 60 | 80 |
| **Theta_s20** | 02 | 04 | 10 | 12 | 14 | 16 | 17 | 21 | 27 | 28 | 29 | 32 | 37 | 45 | 47 | 51 | 53 | 56 | 59 | 60 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 14 | 16 | 17 | 18 | 27 | 29 | 32 | 37 | 42 | 44 | 45 | 47 | 51 | 53 | 59 | 73 |
| **ETS_s20** | 02 | 04 | 10 | 12 | 14 | 16 | 17 | 21 | 27 | 28 | 29 | 32 | 37 | 45 | 47 | 51 | 53 | 56 | 59 | 60 |
| **NPTS_s20** | 02 | 09 | 11 | 12 | 14 | 21 | 27 | 32 | 33 | 34 | 35 | 37 | 43 | 52 | 53 | 57 | 61 | 62 | 68 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 27 | 32 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 12, 14, 27, 32
- **≥5/6 models**: (8 numbers) 02, 12, 14, 21, 27, 32, 37, 53
- **≥4/6 models**: (15 numbers) 02, 04, 10, 12, 14, 16, 17, 21, 27, 32, 37, 45, 47, 51, 53
- **≥3/6 models**: (22 numbers) 02, 04, 10, 11, 12, 14, 16, 17, 21, 27, 28, 29, 32, 37, 45, 47, 51, 53, 56, 59, 60, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 14 | 6/6 ██████ |
| 32 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 21 | 5/6 █████ |
| 37 | 5/6 █████ |
| 53 | 5/6 █████ |
| 45 | 4/6 ████ |
| 47 | 4/6 ████ |
| 04 | 4/6 ████ |
| 16 | 4/6 ████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 17 | 4/6 ████ |
| 60 | 3/6 ███ |
| 11 | 3/6 ███ |
| 56 | 3/6 ███ |
| 28 | 3/6 ███ |
| 29 | 3/6 ███ |
| 59 | 3/6 ███ |
| 73 | 3/6 ███ |
| 80 | 2/6 ██ |
| 62 | 2/6 ██ |
| 52 | 2/6 ██ |
| 57 | 2/6 ██ |
| 68 | 2/6 ██ |
| 35 | 2/6 ██ |
| 34 | 2/6 ██ |
| 33 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
