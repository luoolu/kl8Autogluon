# KL8 Sparse Statistical Predictions — 2026-09-19

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2072 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 05 | 08 | 09 | 10 | 26 | 28 | 29 | 31 | 43 | 51 | 52 | 53 | 62 | 65 | 66 | 70 | 73 | 76 | 78 |
| **Theta_s20** | 04 | 05 | 08 | 09 | 10 | 28 | 29 | 31 | 35 | 50 | 51 | 52 | 53 | 55 | 65 | 66 | 70 | 73 | 76 | 78 |
| **Theta_s40** | 04 | 08 | 09 | 10 | 28 | 29 | 31 | 35 | 37 | 44 | 50 | 51 | 53 | 55 | 65 | 66 | 68 | 73 | 76 | 78 |
| **ETS_s20** | 04 | 05 | 08 | 09 | 10 | 28 | 29 | 31 | 35 | 50 | 51 | 52 | 53 | 55 | 65 | 66 | 70 | 73 | 76 | 78 |
| **NPTS_s20** | 02 | 04 | 08 | 09 | 12 | 13 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 52 | 56 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 09 | 12 | 13 | 14 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 09, 73
- **≥5/6 models**: (6 numbers) 04, 08, 09, 35, 52, 73
- **≥4/6 models**: (18 numbers) 04, 05, 08, 09, 10, 28, 29, 31, 35, 50, 51, 52, 53, 65, 66, 73, 76, 78
- **≥3/6 models**: (20 numbers) 04, 05, 08, 09, 10, 28, 29, 31, 35, 50, 51, 52, 53, 55, 65, 66, 70, 73, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 08 | 5/6 █████ |
| 04 | 5/6 █████ |
| 52 | 5/6 █████ |
| 35 | 5/6 █████ |
| 53 | 4/6 ████ |
| 51 | 4/6 ████ |
| 29 | 4/6 ████ |
| 76 | 4/6 ████ |
| 65 | 4/6 ████ |
| 66 | 4/6 ████ |
| 10 | 4/6 ████ |
| 28 | 4/6 ████ |
| 31 | 4/6 ████ |
| 05 | 4/6 ████ |
| 78 | 4/6 ████ |
| 50 | 4/6 ████ |
| 70 | 3/6 ███ |
| 55 | 3/6 ███ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 69 | 2/6 ██ |
| 34 | 2/6 ██ |
| 21 | 2/6 ██ |
| 56 | 2/6 ██ |
| 77 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
