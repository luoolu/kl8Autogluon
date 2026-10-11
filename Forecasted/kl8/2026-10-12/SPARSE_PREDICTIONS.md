# KL8 Sparse Statistical Predictions — 2026-10-12

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2091 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 03 | 06 | 07 | 08 | 09 | 16 | 27 | 35 | 44 | 45 | 48 | 54 | 59 | 60 | 65 | 68 | 73 | 79 |
| **Theta_s20** | 02 | 07 | 08 | 09 | 13 | 16 | 26 | 31 | 35 | 44 | 45 | 48 | 50 | 54 | 59 | 60 | 65 | 68 | 73 | 79 |
| **Theta_s40** | 02 | 07 | 08 | 09 | 16 | 26 | 31 | 35 | 44 | 50 | 51 | 54 | 59 | 60 | 61 | 62 | 65 | 68 | 73 | 79 |
| **ETS_s20** | 02 | 07 | 08 | 09 | 13 | 16 | 26 | 31 | 35 | 44 | 45 | 48 | 50 | 54 | 59 | 60 | 65 | 68 | 73 | 79 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 36 | 41 | 46 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 09, 73
- **≥5/6 models**: (5 numbers) 02, 08, 09, 26, 73
- **≥4/6 models**: (17 numbers) 02, 07, 08, 09, 13, 16, 26, 35, 44, 50, 54, 59, 60, 65, 68, 73, 79
- **≥3/6 models**: (21 numbers) 02, 07, 08, 09, 13, 16, 26, 27, 31, 35, 44, 45, 48, 50, 54, 59, 60, 65, 68, 73, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 08 | 5/6 █████ |
| 26 | 5/6 █████ |
| 07 | 4/6 ████ |
| 60 | 4/6 ████ |
| 35 | 4/6 ████ |
| 44 | 4/6 ████ |
| 54 | 4/6 ████ |
| 16 | 4/6 ████ |
| 68 | 4/6 ████ |
| 79 | 4/6 ████ |
| 59 | 4/6 ████ |
| 65 | 4/6 ████ |
| 50 | 4/6 ████ |
| 13 | 4/6 ████ |
| 48 | 3/6 ███ |
| 45 | 3/6 ███ |
| 27 | 3/6 ███ |
| 31 | 3/6 ███ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 34 | 2/6 ██ |
| 41 | 2/6 ██ |
| 64 | 2/6 ██ |
| 77 | 2/6 ██ |
| 58 | 2/6 ██ |
| 69 | 2/6 ██ |
| 21 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
