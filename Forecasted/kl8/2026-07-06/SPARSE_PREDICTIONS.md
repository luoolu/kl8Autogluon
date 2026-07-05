# KL8 Sparse Statistical Predictions — 2026-07-06

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1997 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 08 | 09 | 16 | 21 | 26 | 27 | 30 | 33 | 36 | 39 | 44 | 54 | 55 | 61 | 63 | 64 | 67 | 76 | 80 |
| **Theta_s20** | 02 | 08 | 09 | 16 | 21 | 25 | 26 | 27 | 30 | 31 | 33 | 39 | 44 | 54 | 55 | 61 | 63 | 76 | 77 | 80 |
| **Theta_s40** | 02 | 08 | 09 | 11 | 16 | 21 | 23 | 24 | 27 | 30 | 31 | 33 | 38 | 39 | 44 | 54 | 61 | 63 | 76 | 77 |
| **ETS_s20** | 02 | 08 | 09 | 16 | 21 | 25 | 26 | 27 | 30 | 31 | 33 | 39 | 44 | 54 | 55 | 61 | 63 | 76 | 77 | 80 |
| **NPTS_s20** | 02 | 05 | 11 | 12 | 13 | 20 | 27 | 33 | 34 | 35 | 38 | 41 | 45 | 46 | 53 | 64 | 68 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 20 | 26 | 27 | 33 | 34 | 35 | 46 | 50 | 53 | 57 | 58 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 33
- **≥5/6 models**: (4 numbers) 02, 27, 33, 80
- **≥4/6 models**: (16 numbers) 02, 08, 09, 16, 21, 26, 27, 30, 33, 39, 44, 54, 61, 63, 76, 80
- **≥3/6 models**: (20 numbers) 02, 08, 09, 11, 16, 21, 26, 27, 30, 31, 33, 39, 44, 54, 55, 61, 63, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 80 | 5/6 █████ |
| 02 | 5/6 █████ |
| 21 | 4/6 ████ |
| 39 | 4/6 ████ |
| 08 | 4/6 ████ |
| 16 | 4/6 ████ |
| 54 | 4/6 ████ |
| 09 | 4/6 ████ |
| 76 | 4/6 ████ |
| 63 | 4/6 ████ |
| 44 | 4/6 ████ |
| 30 | 4/6 ████ |
| 26 | 4/6 ████ |
| 61 | 4/6 ████ |
| 55 | 3/6 ███ |
| 31 | 3/6 ███ |
| 77 | 3/6 ███ |
| 11 | 3/6 ███ |
| 64 | 2/6 ██ |
| 25 | 2/6 ██ |
| 38 | 2/6 ██ |
| 71 | 2/6 ██ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 35 | 2/6 ██ |
| 53 | 2/6 ██ |
| 68 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
