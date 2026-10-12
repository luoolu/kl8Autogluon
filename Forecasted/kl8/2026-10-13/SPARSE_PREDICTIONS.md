# KL8 Sparse Statistical Predictions — 2026-10-13

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2092 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 07 | 16 | 20 | 22 | 30 | 31 | 35 | 40 | 41 | 44 | 45 | 50 | 52 | 54 | 59 | 60 | 63 | 73 |
| **Theta_s20** | 02 | 07 | 09 | 16 | 20 | 30 | 31 | 35 | 40 | 41 | 44 | 45 | 48 | 50 | 52 | 54 | 56 | 59 | 60 | 73 |
| **Theta_s40** | 02 | 07 | 08 | 09 | 20 | 31 | 35 | 44 | 45 | 50 | 51 | 52 | 54 | 56 | 59 | 60 | 62 | 65 | 73 | 79 |
| **ETS_s20** | 02 | 07 | 09 | 16 | 20 | 30 | 31 | 35 | 40 | 41 | 44 | 45 | 48 | 50 | 52 | 54 | 56 | 59 | 60 | 73 |
| **NPTS_s20** | 02 | 09 | 12 | 13 | 20 | 21 | 26 | 27 | 28 | 32 | 34 | 36 | 41 | 46 | 56 | 58 | 64 | 69 | 71 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 02
- **≥5/6 models**: (7 numbers) 02, 09, 20, 41, 50, 56, 73
- **≥4/6 models**: (16 numbers) 02, 07, 09, 20, 31, 35, 41, 44, 45, 50, 52, 54, 56, 59, 60, 73
- **≥3/6 models**: (19 numbers) 02, 07, 09, 16, 20, 30, 31, 35, 40, 41, 44, 45, 50, 52, 54, 56, 59, 60, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 41 | 5/6 █████ |
| 50 | 5/6 █████ |
| 20 | 5/6 █████ |
| 09 | 5/6 █████ |
| 56 | 5/6 █████ |
| 44 | 4/6 ████ |
| 45 | 4/6 ████ |
| 07 | 4/6 ████ |
| 59 | 4/6 ████ |
| 60 | 4/6 ████ |
| 35 | 4/6 ████ |
| 31 | 4/6 ████ |
| 54 | 4/6 ████ |
| 52 | 4/6 ████ |
| 40 | 3/6 ███ |
| 16 | 3/6 ███ |
| 30 | 3/6 ███ |
| 48 | 2/6 ██ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 34 | 2/6 ██ |
| 64 | 2/6 ██ |
| 58 | 2/6 ██ |
| 77 | 2/6 ██ |
| 26 | 2/6 ██ |
| 13 | 2/6 ██ |
| 32 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
