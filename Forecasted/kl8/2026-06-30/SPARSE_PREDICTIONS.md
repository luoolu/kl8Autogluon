# KL8 Sparse Statistical Predictions — 2026-06-30

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1991 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 09 | 16 | 21 | 24 | 25 | 27 | 31 | 33 | 35 | 39 | 40 | 41 | 43 | 49 | 57 | 61 | 66 | 73 |
| **Theta_s20** | 02 | 08 | 09 | 16 | 17 | 21 | 24 | 25 | 27 | 31 | 33 | 35 | 39 | 41 | 49 | 57 | 58 | 61 | 66 | 73 |
| **Theta_s40** | 02 | 08 | 09 | 12 | 17 | 18 | 24 | 27 | 30 | 31 | 33 | 35 | 38 | 39 | 49 | 57 | 58 | 61 | 66 | 77 |
| **ETS_s20** | 02 | 08 | 09 | 16 | 17 | 21 | 24 | 25 | 27 | 31 | 33 | 35 | 39 | 41 | 49 | 57 | 58 | 61 | 66 | 73 |
| **NPTS_s20** | 02 | 07 | 11 | 13 | 20 | 26 | 27 | 33 | 34 | 35 | 37 | 46 | 50 | 53 | 57 | 58 | 68 | 71 | 76 | 80 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 37 | 46 | 50 | 53 | 57 | 58 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 27, 33, 35, 57
- **≥5/6 models**: (6 numbers) 02, 27, 33, 35, 57, 58
- **≥4/6 models**: (14 numbers) 02, 09, 24, 27, 31, 33, 35, 39, 49, 57, 58, 61, 66, 73
- **≥3/6 models**: (20 numbers) 02, 08, 09, 16, 17, 21, 24, 25, 27, 31, 33, 35, 39, 41, 49, 57, 58, 61, 66, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 58 | 5/6 █████ |
| 24 | 4/6 ████ |
| 61 | 4/6 ████ |
| 09 | 4/6 ████ |
| 31 | 4/6 ████ |
| 49 | 4/6 ████ |
| 73 | 4/6 ████ |
| 66 | 4/6 ████ |
| 39 | 4/6 ████ |
| 25 | 3/6 ███ |
| 21 | 3/6 ███ |
| 16 | 3/6 ███ |
| 41 | 3/6 ███ |
| 08 | 3/6 ███ |
| 17 | 3/6 ███ |
| 71 | 2/6 ██ |
| 20 | 2/6 ██ |
| 11 | 2/6 ██ |
| 46 | 2/6 ██ |
| 13 | 2/6 ██ |
| 80 | 2/6 ██ |
| 37 | 2/6 ██ |
| 53 | 2/6 ██ |
| 26 | 2/6 ██ |
| 68 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
