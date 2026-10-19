# KL8 Sparse Statistical Predictions — 2026-10-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2099 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 06 | 09 | 11 | 15 | 17 | 22 | 30 | 31 | 32 | 37 | 38 | 39 | 48 | 49 | 51 | 60 | 66 | 67 | 72 |
| **Theta_s20** | 09 | 11 | 15 | 17 | 31 | 35 | 37 | 39 | 45 | 48 | 49 | 51 | 54 | 60 | 63 | 65 | 66 | 67 | 72 | 73 |
| **Theta_s40** | 09 | 11 | 15 | 17 | 31 | 35 | 37 | 39 | 44 | 45 | 48 | 51 | 54 | 55 | 60 | 63 | 65 | 66 | 72 | 73 |
| **ETS_s20** | 09 | 11 | 15 | 17 | 31 | 35 | 37 | 39 | 45 | 48 | 49 | 51 | 54 | 60 | 63 | 65 | 66 | 67 | 72 | 73 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 25 | 26 | 27 | 32 | 34 | 41 | 46 | 51 | 56 | 58 | 64 | 71 | 80 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 09
- **≥5/6 models**: (2 numbers) 09, 51
- **≥4/6 models**: (13 numbers) 09, 11, 15, 17, 31, 37, 39, 48, 51, 60, 66, 72, 73
- **≥3/6 models**: (21 numbers) 09, 11, 15, 17, 31, 32, 35, 37, 39, 45, 48, 49, 51, 54, 60, 63, 65, 66, 67, 72, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 51 | 5/6 █████ |
| 48 | 4/6 ████ |
| 39 | 4/6 ████ |
| 60 | 4/6 ████ |
| 17 | 4/6 ████ |
| 11 | 4/6 ████ |
| 31 | 4/6 ████ |
| 37 | 4/6 ████ |
| 15 | 4/6 ████ |
| 72 | 4/6 ████ |
| 66 | 4/6 ████ |
| 73 | 4/6 ████ |
| 49 | 3/6 ███ |
| 67 | 3/6 ███ |
| 32 | 3/6 ███ |
| 65 | 3/6 ███ |
| 45 | 3/6 ███ |
| 63 | 3/6 ███ |
| 35 | 3/6 ███ |
| 54 | 3/6 ███ |
| 27 | 2/6 ██ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 41 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 58 | 2/6 ██ |
| 08 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
