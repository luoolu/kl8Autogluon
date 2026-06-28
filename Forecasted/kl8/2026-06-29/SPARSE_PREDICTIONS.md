# KL8 Sparse Statistical Predictions — 2026-06-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1990 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 06 | 08 | 17 | 21 | 24 | 25 | 27 | 31 | 33 | 35 | 39 | 40 | 48 | 56 | 58 | 61 | 66 | 73 |
| **Theta_s20** | 01 | 02 | 08 | 12 | 17 | 18 | 24 | 25 | 31 | 33 | 35 | 37 | 39 | 40 | 56 | 58 | 61 | 66 | 73 | 76 |
| **Theta_s40** | 02 | 08 | 12 | 17 | 18 | 24 | 27 | 30 | 31 | 33 | 35 | 37 | 38 | 39 | 58 | 61 | 66 | 71 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 08 | 12 | 17 | 18 | 24 | 25 | 31 | 33 | 35 | 37 | 39 | 40 | 56 | 58 | 61 | 66 | 73 | 76 |
| **NPTS_s20** | 02 | 07 | 11 | 13 | 20 | 27 | 33 | 34 | 35 | 37 | 46 | 50 | 57 | 58 | 63 | 68 | 71 | 73 | 76 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 34 | 35 | 37 | 46 | 53 | 57 | 58 | 71 | 73 | 76 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 33, 35, 58
- **≥5/6 models**: (7 numbers) 02, 33, 35, 37, 58, 73, 76
- **≥4/6 models**: (16 numbers) 01, 02, 08, 17, 24, 27, 31, 33, 35, 37, 39, 58, 61, 66, 73, 76
- **≥3/6 models**: (22 numbers) 01, 02, 08, 12, 17, 18, 24, 25, 27, 31, 33, 35, 37, 39, 40, 56, 58, 61, 66, 71, 73, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 58 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 37 | 5/6 █████ |
| 76 | 5/6 █████ |
| 61 | 4/6 ████ |
| 31 | 4/6 ████ |
| 66 | 4/6 ████ |
| 39 | 4/6 ████ |
| 24 | 4/6 ████ |
| 08 | 4/6 ████ |
| 01 | 4/6 ████ |
| 27 | 4/6 ████ |
| 17 | 4/6 ████ |
| 25 | 3/6 ███ |
| 40 | 3/6 ███ |
| 56 | 3/6 ███ |
| 18 | 3/6 ███ |
| 12 | 3/6 ███ |
| 71 | 3/6 ███ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 13 | 2/6 ██ |
| 11 | 2/6 ██ |
| 57 | 2/6 ██ |
| 80 | 2/6 ██ |
| 34 | 2/6 ██ |
| 07 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
