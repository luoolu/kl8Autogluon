# KL8 Sparse Statistical Predictions — 2026-09-18

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2071 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 05 | 08 | 23 | 29 | 31 | 34 | 35 | 39 | 50 | 51 | 53 | 55 | 59 | 65 | 68 | 73 | 74 | 76 | 78 |
| **Theta_s20** | 04 | 05 | 08 | 09 | 28 | 29 | 31 | 34 | 35 | 39 | 50 | 51 | 53 | 55 | 63 | 65 | 68 | 73 | 76 | 78 |
| **Theta_s40** | 03 | 05 | 08 | 09 | 15 | 21 | 28 | 29 | 31 | 35 | 37 | 44 | 50 | 51 | 53 | 55 | 65 | 68 | 73 | 78 |
| **ETS_s20** | 04 | 05 | 08 | 09 | 28 | 29 | 31 | 34 | 35 | 39 | 50 | 51 | 53 | 55 | 63 | 65 | 68 | 73 | 76 | 78 |
| **NPTS_s20** | 02 | 04 | 08 | 09 | 12 | 13 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 52 | 56 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 09 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 35, 73
- **≥5/6 models**: (7 numbers) 05, 08, 09, 34, 35, 50, 73
- **≥4/6 models**: (16 numbers) 04, 05, 08, 09, 29, 31, 34, 35, 50, 51, 53, 55, 65, 68, 73, 78
- **≥3/6 models**: (20 numbers) 04, 05, 08, 09, 21, 28, 29, 31, 34, 35, 39, 50, 51, 53, 55, 65, 68, 73, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 05 | 5/6 █████ |
| 08 | 5/6 █████ |
| 34 | 5/6 █████ |
| 50 | 5/6 █████ |
| 09 | 5/6 █████ |
| 65 | 4/6 ████ |
| 31 | 4/6 ████ |
| 53 | 4/6 ████ |
| 78 | 4/6 ████ |
| 51 | 4/6 ████ |
| 04 | 4/6 ████ |
| 29 | 4/6 ████ |
| 55 | 4/6 ████ |
| 68 | 4/6 ████ |
| 76 | 3/6 ███ |
| 39 | 3/6 ███ |
| 28 | 3/6 ███ |
| 21 | 3/6 ███ |
| 63 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 02 | 2/6 ██ |
| 69 | 2/6 ██ |
| 52 | 2/6 ██ |
| 77 | 2/6 ██ |
| 56 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
