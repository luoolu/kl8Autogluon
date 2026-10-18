# KL8 Sparse Statistical Predictions — 2026-10-19

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2098 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 09 | 11 | 17 | 23 | 27 | 30 | 32 | 37 | 38 | 39 | 45 | 48 | 51 | 55 | 60 | 63 | 65 | 66 | 67 | 73 |
| **Theta_s20** | 09 | 11 | 27 | 30 | 31 | 35 | 37 | 39 | 44 | 45 | 48 | 51 | 54 | 55 | 60 | 63 | 65 | 66 | 67 | 73 |
| **Theta_s40** | 02 | 07 | 09 | 11 | 31 | 35 | 37 | 44 | 45 | 48 | 51 | 54 | 55 | 56 | 60 | 62 | 63 | 65 | 66 | 73 |
| **ETS_s20** | 09 | 11 | 27 | 30 | 31 | 35 | 37 | 39 | 44 | 45 | 48 | 51 | 54 | 55 | 60 | 63 | 65 | 66 | 67 | 73 |
| **NPTS_s20** | 02 | 03 | 08 | 09 | 12 | 13 | 14 | 21 | 25 | 26 | 27 | 34 | 36 | 41 | 46 | 58 | 59 | 64 | 71 | 80 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 09
- **≥5/6 models**: (3 numbers) 09, 27, 73
- **≥4/6 models**: (13 numbers) 09, 11, 27, 37, 45, 48, 51, 55, 60, 63, 65, 66, 73
- **≥3/6 models**: (21 numbers) 02, 09, 11, 27, 30, 31, 35, 37, 39, 44, 45, 48, 51, 54, 55, 60, 63, 65, 66, 67, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 27 | 5/6 █████ |
| 73 | 5/6 █████ |
| 11 | 4/6 ████ |
| 37 | 4/6 ████ |
| 48 | 4/6 ████ |
| 51 | 4/6 ████ |
| 66 | 4/6 ████ |
| 55 | 4/6 ████ |
| 60 | 4/6 ████ |
| 65 | 4/6 ████ |
| 63 | 4/6 ████ |
| 45 | 4/6 ████ |
| 67 | 3/6 ███ |
| 30 | 3/6 ███ |
| 39 | 3/6 ███ |
| 35 | 3/6 ███ |
| 54 | 3/6 ███ |
| 31 | 3/6 ███ |
| 44 | 3/6 ███ |
| 02 | 3/6 ███ |
| 32 | 2/6 ██ |
| 56 | 2/6 ██ |
| 12 | 2/6 ██ |
| 41 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 58 | 2/6 ██ |
| 71 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
