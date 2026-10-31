# KL8 Sparse Statistical Predictions — 2026-11-01

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2111 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 04 | 05 | 09 | 16 | 19 | 25 | 27 | 28 | 33 | 40 | 47 | 52 | 56 | 58 | 68 | 69 | 72 | 73 | 75 |
| **Theta_s20** | 05 | 09 | 11 | 16 | 19 | 22 | 25 | 27 | 43 | 47 | 52 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **Theta_s40** | 07 | 09 | 11 | 16 | 27 | 31 | 41 | 43 | 44 | 47 | 52 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 05 | 09 | 11 | 16 | 19 | 22 | 25 | 27 | 43 | 47 | 52 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 12 | 16 | 18 | 20 | 21 | 25 | 26 | 27 | 29 | 35 | 41 | 46 | 52 | 53 | 57 | 66 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 35 | 41 | 46 | 52 | 53 | 56 | 57 | 63 | 66 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 27, 52, 73
- **≥5/6 models**: (7 numbers) 09, 16, 27, 52, 56, 66, 73
- **≥4/6 models**: (13 numbers) 09, 16, 25, 27, 47, 52, 56, 58, 66, 68, 72, 73, 75
- **≥3/6 models**: (20 numbers) 05, 09, 11, 16, 19, 25, 27, 41, 43, 47, 52, 56, 58, 61, 66, 68, 72, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 52 | 6/6 ██████ |
| 56 | 5/6 █████ |
| 09 | 5/6 █████ |
| 16 | 5/6 █████ |
| 66 | 5/6 █████ |
| 47 | 4/6 ████ |
| 58 | 4/6 ████ |
| 25 | 4/6 ████ |
| 75 | 4/6 ████ |
| 72 | 4/6 ████ |
| 68 | 4/6 ████ |
| 05 | 3/6 ███ |
| 19 | 3/6 ███ |
| 11 | 3/6 ███ |
| 43 | 3/6 ███ |
| 78 | 3/6 ███ |
| 61 | 3/6 ███ |
| 41 | 3/6 ███ |
| 22 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 57 | 2/6 ██ |
| 26 | 2/6 ██ |
| 71 | 2/6 ██ |
| 21 | 2/6 ██ |
| 74 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
