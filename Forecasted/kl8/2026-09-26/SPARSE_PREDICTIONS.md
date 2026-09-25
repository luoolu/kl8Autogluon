# KL8 Sparse Statistical Predictions — 2026-09-26

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2079 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 04 | 07 | 08 | 13 | 15 | 23 | 24 | 31 | 35 | 47 | 50 | 51 | 54 | 57 | 65 | 74 | 76 | 78 |
| **Theta_s20** | 01 | 02 | 04 | 08 | 10 | 13 | 23 | 24 | 31 | 35 | 47 | 50 | 51 | 54 | 62 | 65 | 73 | 74 | 76 | 78 |
| **Theta_s40** | 02 | 04 | 08 | 10 | 24 | 28 | 31 | 35 | 44 | 47 | 50 | 51 | 53 | 55 | 62 | 65 | 73 | 74 | 76 | 78 |
| **ETS_s20** | 01 | 02 | 04 | 08 | 10 | 13 | 23 | 24 | 31 | 35 | 47 | 50 | 51 | 54 | 62 | 65 | 73 | 74 | 76 | 78 |
| **NPTS_s20** | 02 | 08 | 09 | 11 | 12 | 21 | 27 | 28 | 32 | 34 | 41 | 52 | 56 | 58 | 63 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 52 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 02
- **≥5/6 models**: (4 numbers) 02, 08, 50, 73
- **≥4/6 models**: (14 numbers) 02, 04, 08, 24, 31, 35, 47, 50, 51, 65, 73, 74, 76, 78
- **≥3/6 models**: (21 numbers) 01, 02, 04, 08, 10, 13, 23, 24, 28, 31, 35, 47, 50, 51, 54, 62, 65, 73, 74, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 08 | 5/6 █████ |
| 50 | 5/6 █████ |
| 73 | 5/6 █████ |
| 24 | 4/6 ████ |
| 31 | 4/6 ████ |
| 04 | 4/6 ████ |
| 74 | 4/6 ████ |
| 76 | 4/6 ████ |
| 35 | 4/6 ████ |
| 65 | 4/6 ████ |
| 51 | 4/6 ████ |
| 47 | 4/6 ████ |
| 78 | 4/6 ████ |
| 13 | 3/6 ███ |
| 54 | 3/6 ███ |
| 01 | 3/6 ███ |
| 23 | 3/6 ███ |
| 62 | 3/6 ███ |
| 10 | 3/6 ███ |
| 28 | 3/6 ███ |
| 15 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 64 | 2/6 ██ |
| 41 | 2/6 ██ |
| 77 | 2/6 ██ |
| 71 | 2/6 ██ |
| 56 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
