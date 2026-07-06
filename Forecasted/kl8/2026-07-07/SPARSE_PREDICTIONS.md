# KL8 Sparse Statistical Predictions — 2026-07-07

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1998 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 11 | 15 | 16 | 20 | 21 | 27 | 33 | 36 | 37 | 39 | 54 | 61 | 62 | 67 | 73 | 76 | 79 | 80 |
| **Theta_s20** | 08 | 09 | 11 | 16 | 20 | 21 | 27 | 30 | 31 | 33 | 35 | 37 | 39 | 44 | 54 | 61 | 62 | 73 | 76 | 79 |
| **Theta_s40** | 02 | 08 | 09 | 11 | 16 | 21 | 27 | 30 | 33 | 37 | 38 | 39 | 44 | 54 | 61 | 62 | 63 | 73 | 76 | 77 |
| **ETS_s20** | 08 | 09 | 11 | 16 | 20 | 21 | 27 | 30 | 31 | 33 | 35 | 37 | 39 | 44 | 54 | 61 | 62 | 73 | 76 | 79 |
| **NPTS_s20** | 02 | 11 | 13 | 14 | 20 | 26 | 27 | 33 | 34 | 35 | 38 | 41 | 45 | 46 | 52 | 53 | 64 | 68 | 71 | 73 |
| **NPTS_s40** | 01 | 02 | 11 | 13 | 14 | 20 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 53 | 57 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 11, 27, 33, 73
- **≥5/6 models**: (5 numbers) 11, 20, 27, 33, 73
- **≥4/6 models**: (16 numbers) 08, 09, 11, 16, 20, 21, 27, 33, 35, 37, 39, 54, 61, 62, 73, 76
- **≥3/6 models**: (20 numbers) 02, 08, 09, 11, 16, 20, 21, 27, 30, 33, 35, 37, 39, 44, 54, 61, 62, 73, 76, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 39 | 4/6 ████ |
| 16 | 4/6 ████ |
| 54 | 4/6 ████ |
| 76 | 4/6 ████ |
| 21 | 4/6 ████ |
| 61 | 4/6 ████ |
| 62 | 4/6 ████ |
| 08 | 4/6 ████ |
| 09 | 4/6 ████ |
| 37 | 4/6 ████ |
| 35 | 4/6 ████ |
| 79 | 3/6 ███ |
| 30 | 3/6 ███ |
| 44 | 3/6 ███ |
| 02 | 3/6 ███ |
| 80 | 2/6 ██ |
| 31 | 2/6 ██ |
| 38 | 2/6 ██ |
| 71 | 2/6 ██ |
| 68 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 34 | 2/6 ██ |
| 13 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
