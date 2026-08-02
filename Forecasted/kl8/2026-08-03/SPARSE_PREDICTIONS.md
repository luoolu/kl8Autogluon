# KL8 Sparse Statistical Predictions — 2026-08-03

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2025 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 10 | 13 | 17 | 21 | 22 | 24 | 29 | 32 | 37 | 40 | 42 | 44 | 51 | 56 | 59 | 60 | 67 | 70 | 73 |
| **Theta_s20** | 02 | 04 | 10 | 12 | 17 | 24 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 46 | 51 | 53 | 56 | 59 | 67 | 73 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 17 | 24 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 45 | 46 | 51 | 53 | 59 | 67 | 73 |
| **ETS_s20** | 02 | 04 | 10 | 12 | 17 | 24 | 27 | 29 | 32 | 37 | 40 | 42 | 44 | 46 | 51 | 53 | 56 | 59 | 67 | 73 |
| **NPTS_s20** | 02 | 05 | 11 | 12 | 14 | 21 | 27 | 28 | 32 | 33 | 34 | 43 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 14 | 20 | 21 | 26 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 57 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 02, 73
- **≥5/6 models**: (7 numbers) 02, 12, 27, 32, 46, 53, 73
- **≥4/6 models**: (18 numbers) 02, 10, 12, 17, 24, 27, 29, 32, 37, 40, 42, 44, 46, 51, 53, 59, 67, 73
- **≥3/6 models**: (21 numbers) 02, 04, 10, 12, 17, 21, 24, 27, 29, 32, 37, 40, 42, 44, 46, 51, 53, 56, 59, 67, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 32 | 5/6 █████ |
| 12 | 5/6 █████ |
| 46 | 5/6 █████ |
| 27 | 5/6 █████ |
| 53 | 5/6 █████ |
| 42 | 4/6 ████ |
| 51 | 4/6 ████ |
| 10 | 4/6 ████ |
| 24 | 4/6 ████ |
| 29 | 4/6 ████ |
| 40 | 4/6 ████ |
| 17 | 4/6 ████ |
| 59 | 4/6 ████ |
| 67 | 4/6 ████ |
| 44 | 4/6 ████ |
| 37 | 4/6 ████ |
| 21 | 3/6 ███ |
| 56 | 3/6 ███ |
| 04 | 3/6 ███ |
| 62 | 2/6 ██ |
| 68 | 2/6 ██ |
| 52 | 2/6 ██ |
| 14 | 2/6 ██ |
| 11 | 2/6 ██ |
| 57 | 2/6 ██ |
| 71 | 2/6 ██ |
| 34 | 2/6 ██ |
| 33 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
