# KL8 Sparse Statistical Predictions — 2026-09-10

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2063 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 09 | 15 | 16 | 20 | 21 | 28 | 32 | 37 | 44 | 50 | 52 | 53 | 55 | 62 | 63 | 66 | 68 | 72 | 75 | 77 |
| **Theta_s20** | 09 | 15 | 17 | 20 | 21 | 28 | 32 | 36 | 37 | 44 | 50 | 52 | 53 | 55 | 61 | 62 | 63 | 68 | 75 | 77 |
| **Theta_s40** | 15 | 17 | 19 | 20 | 21 | 28 | 32 | 33 | 35 | 36 | 37 | 44 | 47 | 51 | 53 | 55 | 61 | 63 | 68 | 75 |
| **ETS_s20** | 09 | 15 | 17 | 20 | 21 | 28 | 32 | 36 | 37 | 44 | 50 | 52 | 53 | 55 | 61 | 62 | 63 | 68 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 52 | 53 | 56 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 52 | 53 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 21, 28, 53
- **≥5/6 models**: (6 numbers) 21, 28, 50, 52, 53, 63
- **≥4/6 models**: (14 numbers) 15, 20, 21, 28, 32, 37, 44, 50, 52, 53, 55, 63, 68, 75
- **≥3/6 models**: (21 numbers) 09, 15, 17, 20, 21, 28, 32, 35, 36, 37, 44, 50, 52, 53, 55, 61, 62, 63, 68, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 6/6 ██████ |
| 28 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 63 | 5/6 █████ |
| 52 | 5/6 █████ |
| 50 | 5/6 █████ |
| 55 | 4/6 ████ |
| 37 | 4/6 ████ |
| 32 | 4/6 ████ |
| 68 | 4/6 ████ |
| 20 | 4/6 ████ |
| 44 | 4/6 ████ |
| 75 | 4/6 ████ |
| 15 | 4/6 ████ |
| 77 | 3/6 ███ |
| 09 | 3/6 ███ |
| 62 | 3/6 ███ |
| 17 | 3/6 ███ |
| 36 | 3/6 ███ |
| 61 | 3/6 ███ |
| 35 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 73 | 2/6 ██ |
| 34 | 2/6 ██ |
| 56 | 2/6 ██ |
| 69 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
