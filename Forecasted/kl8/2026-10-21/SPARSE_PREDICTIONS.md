# KL8 Sparse Statistical Predictions — 2026-10-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2100 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 31 | 37 | 38 | 39 | 43 | 44 | 48 | 49 | 60 | 67 | 70 |
| **Theta_s20** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 31 | 37 | 38 | 39 | 44 | 48 | 49 | 51 | 60 | 65 | 73 |
| **Theta_s40** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 30 | 31 | 35 | 37 | 39 | 44 | 48 | 51 | 54 | 60 | 63 | 65 | 73 |
| **ETS_s20** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 31 | 37 | 38 | 39 | 44 | 48 | 49 | 51 | 60 | 65 | 73 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 34 | 41 | 46 | 53 | 57 | 58 | 64 | 66 | 71 | 77 | 80 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 53 | 56 | 58 | 64 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 08, 09
- **≥5/6 models**: (3 numbers) 08, 09, 27
- **≥4/6 models**: (16 numbers) 01, 08, 09, 11, 15, 17, 23, 27, 30, 31, 37, 39, 44, 48, 60, 73
- **≥3/6 models**: (20 numbers) 01, 08, 09, 11, 15, 17, 23, 27, 30, 31, 37, 38, 39, 44, 48, 49, 51, 60, 65, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 08 | 6/6 ██████ |
| 27 | 5/6 █████ |
| 11 | 4/6 ████ |
| 15 | 4/6 ████ |
| 01 | 4/6 ████ |
| 48 | 4/6 ████ |
| 30 | 4/6 ████ |
| 39 | 4/6 ████ |
| 60 | 4/6 ████ |
| 23 | 4/6 ████ |
| 17 | 4/6 ████ |
| 44 | 4/6 ████ |
| 31 | 4/6 ████ |
| 37 | 4/6 ████ |
| 73 | 4/6 ████ |
| 38 | 3/6 ███ |
| 49 | 3/6 ███ |
| 51 | 3/6 ███ |
| 65 | 3/6 ███ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 41 | 2/6 ██ |
| 58 | 2/6 ██ |
| 21 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 13 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
