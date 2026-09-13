# KL8 Sparse Statistical Predictions — 2026-09-14

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2067 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 08 | 09 | 10 | 16 | 18 | 20 | 29 | 31 | 36 | 37 | 53 | 54 | 55 | 56 | 63 | 65 | 70 | 75 | 78 |
| **Theta_s20** | 03 | 09 | 15 | 18 | 20 | 21 | 29 | 31 | 36 | 37 | 44 | 51 | 53 | 55 | 56 | 63 | 65 | 68 | 75 | 78 |
| **Theta_s40** | 03 | 09 | 15 | 18 | 20 | 21 | 28 | 36 | 37 | 44 | 47 | 51 | 53 | 55 | 56 | 61 | 63 | 68 | 75 | 78 |
| **ETS_s20** | 03 | 09 | 15 | 18 | 20 | 21 | 29 | 31 | 36 | 37 | 44 | 51 | 53 | 55 | 56 | 63 | 65 | 68 | 75 | 78 |
| **NPTS_s20** | 02 | 05 | 08 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 41 | 46 | 50 | 52 | 56 | 58 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 58 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 56
- **≥5/6 models**: (3 numbers) 21, 56, 63
- **≥4/6 models**: (13 numbers) 03, 09, 18, 20, 21, 36, 37, 53, 55, 56, 63, 75, 78
- **≥3/6 models**: (21 numbers) 03, 09, 15, 18, 20, 21, 28, 29, 31, 36, 37, 44, 51, 53, 55, 56, 63, 65, 68, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 56 | 6/6 ██████ |
| 63 | 5/6 █████ |
| 21 | 5/6 █████ |
| 53 | 4/6 ████ |
| 55 | 4/6 ████ |
| 18 | 4/6 ████ |
| 09 | 4/6 ████ |
| 78 | 4/6 ████ |
| 20 | 4/6 ████ |
| 36 | 4/6 ████ |
| 37 | 4/6 ████ |
| 75 | 4/6 ████ |
| 03 | 4/6 ████ |
| 31 | 3/6 ███ |
| 29 | 3/6 ███ |
| 65 | 3/6 ███ |
| 68 | 3/6 ███ |
| 44 | 3/6 ███ |
| 15 | 3/6 ███ |
| 51 | 3/6 ███ |
| 28 | 3/6 ███ |
| 08 | 2/6 ██ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 73 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 13 | 2/6 ██ |
| 34 | 2/6 ██ |
| 50 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
