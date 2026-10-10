# KL8 Sparse Statistical Predictions — 2026-10-11

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2090 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 07 | 13 | 15 | 16 | 25 | 26 | 31 | 35 | 44 | 45 | 46 | 49 | 50 | 54 | 59 | 60 | 73 | 79 |
| **Theta_s20** | 01 | 02 | 07 | 09 | 13 | 16 | 26 | 31 | 35 | 44 | 45 | 46 | 50 | 51 | 54 | 59 | 60 | 62 | 73 | 79 |
| **Theta_s40** | 02 | 07 | 09 | 13 | 26 | 31 | 35 | 44 | 45 | 50 | 51 | 54 | 55 | 59 | 60 | 61 | 62 | 72 | 73 | 79 |
| **ETS_s20** | 01 | 02 | 07 | 09 | 13 | 16 | 26 | 31 | 35 | 44 | 45 | 46 | 50 | 51 | 54 | 59 | 60 | 62 | 73 | 79 |
| **NPTS_s20** | 02 | 03 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 36 | 41 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 13, 73
- **≥5/6 models**: (6 numbers) 02, 09, 13, 26, 50, 73
- **≥4/6 models**: (16 numbers) 02, 07, 09, 13, 26, 31, 35, 44, 45, 46, 50, 54, 59, 60, 73, 79
- **≥3/6 models**: (20 numbers) 01, 02, 07, 09, 13, 16, 26, 31, 35, 44, 45, 46, 50, 51, 54, 59, 60, 62, 73, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 13 | 6/6 ██████ |
| 26 | 5/6 █████ |
| 50 | 5/6 █████ |
| 09 | 5/6 █████ |
| 35 | 4/6 ████ |
| 07 | 4/6 ████ |
| 45 | 4/6 ████ |
| 60 | 4/6 ████ |
| 79 | 4/6 ████ |
| 59 | 4/6 ████ |
| 44 | 4/6 ████ |
| 54 | 4/6 ████ |
| 46 | 4/6 ████ |
| 31 | 4/6 ████ |
| 01 | 3/6 ███ |
| 16 | 3/6 ███ |
| 62 | 3/6 ███ |
| 51 | 3/6 ███ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 69 | 2/6 ██ |
| 08 | 2/6 ██ |
| 34 | 2/6 ██ |
| 41 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 77 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
