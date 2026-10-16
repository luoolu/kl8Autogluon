# KL8 Sparse Statistical Predictions — 2026-10-17

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2096 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 09 | 27 | 31 | 35 | 38 | 39 | 44 | 45 | 48 | 51 | 54 | 55 | 56 | 60 | 63 | 64 | 65 | 68 | 73 | 78 |
| **Theta_s20** | 09 | 11 | 27 | 31 | 35 | 44 | 45 | 48 | 51 | 54 | 55 | 56 | 60 | 63 | 64 | 65 | 68 | 72 | 73 | 78 |
| **Theta_s40** | 02 | 07 | 09 | 31 | 35 | 44 | 45 | 48 | 50 | 51 | 54 | 55 | 56 | 60 | 63 | 65 | 68 | 72 | 73 | 78 |
| **ETS_s20** | 09 | 11 | 27 | 31 | 35 | 44 | 45 | 48 | 51 | 54 | 55 | 56 | 60 | 63 | 64 | 65 | 68 | 72 | 73 | 78 |
| **NPTS_s20** | 02 | 03 | 08 | 09 | 12 | 13 | 14 | 20 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 56 | 58 | 64 | 69 | 71 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 09, 56
- **≥5/6 models**: (5 numbers) 09, 27, 56, 64, 73
- **≥4/6 models**: (18 numbers) 09, 27, 31, 35, 44, 45, 48, 51, 54, 55, 56, 60, 63, 64, 65, 68, 73, 78
- **≥3/6 models**: (20 numbers) 02, 09, 27, 31, 35, 44, 45, 48, 51, 54, 55, 56, 60, 63, 64, 65, 68, 72, 73, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 56 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 64 | 5/6 █████ |
| 27 | 5/6 █████ |
| 73 | 5/6 █████ |
| 63 | 4/6 ████ |
| 31 | 4/6 ████ |
| 48 | 4/6 ████ |
| 51 | 4/6 ████ |
| 35 | 4/6 ████ |
| 54 | 4/6 ████ |
| 68 | 4/6 ████ |
| 65 | 4/6 ████ |
| 44 | 4/6 ████ |
| 78 | 4/6 ████ |
| 55 | 4/6 ████ |
| 60 | 4/6 ████ |
| 45 | 4/6 ████ |
| 72 | 3/6 ███ |
| 02 | 3/6 ███ |
| 11 | 2/6 ██ |
| 50 | 2/6 ██ |
| 41 | 2/6 ██ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 46 | 2/6 ██ |
| 58 | 2/6 ██ |
| 71 | 2/6 ██ |
| 34 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
