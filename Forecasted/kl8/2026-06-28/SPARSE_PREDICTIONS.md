# KL8 Sparse Statistical Predictions — 2026-06-28

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1989 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 08 | 09 | 12 | 13 | 16 | 17 | 24 | 25 | 31 | 33 | 35 | 42 | 46 | 48 | 61 | 66 | 74 | 76 |
| **Theta_s20** | 01 | 02 | 08 | 09 | 12 | 13 | 17 | 24 | 30 | 31 | 33 | 35 | 39 | 42 | 61 | 66 | 71 | 74 | 76 | 77 |
| **Theta_s40** | 01 | 02 | 08 | 12 | 17 | 18 | 24 | 30 | 33 | 35 | 38 | 39 | 49 | 50 | 57 | 66 | 69 | 71 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 08 | 09 | 12 | 13 | 17 | 24 | 30 | 31 | 33 | 35 | 39 | 42 | 61 | 66 | 71 | 74 | 76 | 77 |
| **NPTS_s20** | 02 | 07 | 11 | 13 | 20 | 27 | 28 | 33 | 35 | 37 | 46 | 53 | 54 | 57 | 58 | 63 | 71 | 73 | 74 | 80 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 46 | 50 | 53 | 54 | 57 | 58 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 33, 35
- **≥5/6 models**: (6 numbers) 02, 13, 33, 35, 71, 74
- **≥4/6 models**: (13 numbers) 01, 02, 08, 12, 13, 17, 24, 33, 35, 66, 71, 74, 76
- **≥3/6 models**: (22 numbers) 01, 02, 08, 09, 12, 13, 17, 24, 30, 31, 33, 35, 39, 42, 46, 57, 61, 66, 71, 74, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 74 | 5/6 █████ |
| 13 | 5/6 █████ |
| 71 | 5/6 █████ |
| 66 | 4/6 ████ |
| 24 | 4/6 ████ |
| 08 | 4/6 ████ |
| 01 | 4/6 ████ |
| 17 | 4/6 ████ |
| 76 | 4/6 ████ |
| 12 | 4/6 ████ |
| 61 | 3/6 ███ |
| 31 | 3/6 ███ |
| 09 | 3/6 ███ |
| 42 | 3/6 ███ |
| 46 | 3/6 ███ |
| 30 | 3/6 ███ |
| 77 | 3/6 ███ |
| 39 | 3/6 ███ |
| 57 | 3/6 ███ |
| 50 | 2/6 ██ |
| 20 | 2/6 ██ |
| 27 | 2/6 ██ |
| 11 | 2/6 ██ |
| 73 | 2/6 ██ |
| 07 | 2/6 ██ |
| 80 | 2/6 ██ |
| 53 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
