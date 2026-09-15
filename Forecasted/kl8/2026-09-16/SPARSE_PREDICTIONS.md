# KL8 Sparse Statistical Predictions — 2026-09-16

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2069 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 05 | 09 | 15 | 28 | 29 | 31 | 34 | 35 | 39 | 42 | 44 | 48 | 53 | 55 | 63 | 65 | 70 | 73 | 78 |
| **Theta_s20** | 03 | 05 | 09 | 15 | 28 | 29 | 31 | 35 | 37 | 39 | 44 | 48 | 50 | 53 | 55 | 61 | 63 | 65 | 73 | 78 |
| **Theta_s40** | 03 | 09 | 15 | 20 | 21 | 28 | 29 | 31 | 35 | 36 | 37 | 44 | 51 | 53 | 55 | 61 | 63 | 65 | 73 | 78 |
| **ETS_s20** | 03 | 05 | 09 | 15 | 28 | 29 | 31 | 35 | 37 | 39 | 44 | 48 | 50 | 53 | 55 | 61 | 63 | 65 | 73 | 78 |
| **NPTS_s20** | 02 | 08 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 35 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 32 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 35, 73
- **≥5/6 models**: (3 numbers) 28, 35, 73
- **≥4/6 models**: (16 numbers) 03, 05, 09, 15, 28, 29, 31, 35, 44, 50, 53, 55, 63, 65, 73, 78
- **≥3/6 models**: (22 numbers) 03, 05, 09, 15, 21, 28, 29, 31, 34, 35, 37, 39, 44, 48, 50, 53, 55, 61, 63, 65, 73, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 28 | 5/6 █████ |
| 53 | 4/6 ████ |
| 31 | 4/6 ████ |
| 55 | 4/6 ████ |
| 09 | 4/6 ████ |
| 05 | 4/6 ████ |
| 78 | 4/6 ████ |
| 03 | 4/6 ████ |
| 29 | 4/6 ████ |
| 65 | 4/6 ████ |
| 15 | 4/6 ████ |
| 44 | 4/6 ████ |
| 63 | 4/6 ████ |
| 50 | 4/6 ████ |
| 39 | 3/6 ███ |
| 34 | 3/6 ███ |
| 48 | 3/6 ███ |
| 37 | 3/6 ███ |
| 61 | 3/6 ███ |
| 21 | 3/6 ███ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 27 | 2/6 ██ |
| 52 | 2/6 ██ |
| 56 | 2/6 ██ |
| 69 | 2/6 ██ |
| 77 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
