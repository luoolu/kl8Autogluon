# KL8 Sparse Statistical Predictions — 2026-06-12

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1973 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 04 | 07 | 10 | 12 | 18 | 24 | 37 | 38 | 44 | 45 | 47 | 59 | 60 | 66 | 70 | 72 | 75 | 77 | 78 |
| **Theta_s20** | 02 | 03 | 04 | 07 | 10 | 12 | 18 | 24 | 30 | 37 | 38 | 45 | 52 | 59 | 60 | 66 | 70 | 72 | 75 | 77 |
| **Theta_s40** | 02 | 03 | 04 | 07 | 10 | 11 | 12 | 14 | 18 | 23 | 24 | 30 | 37 | 38 | 45 | 50 | 60 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 03 | 04 | 07 | 10 | 12 | 18 | 24 | 30 | 37 | 38 | 45 | 52 | 59 | 60 | 66 | 70 | 72 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 50 | 53 | 57 | 65 | 71 | 73 | 76 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 07, 10
- **≥5/6 models**: (4 numbers) 02, 03, 07, 10
- **≥4/6 models**: (15 numbers) 02, 03, 04, 07, 10, 12, 18, 24, 37, 38, 45, 60, 66, 75, 77
- **≥3/6 models**: (20 numbers) 02, 03, 04, 07, 10, 11, 12, 18, 24, 30, 37, 38, 45, 59, 60, 66, 70, 72, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 10 | 6/6 ██████ |
| 07 | 6/6 ██████ |
| 03 | 5/6 █████ |
| 02 | 5/6 █████ |
| 77 | 4/6 ████ |
| 37 | 4/6 ████ |
| 12 | 4/6 ████ |
| 45 | 4/6 ████ |
| 38 | 4/6 ████ |
| 24 | 4/6 ████ |
| 18 | 4/6 ████ |
| 75 | 4/6 ████ |
| 04 | 4/6 ████ |
| 60 | 4/6 ████ |
| 66 | 4/6 ████ |
| 59 | 3/6 ███ |
| 70 | 3/6 ███ |
| 72 | 3/6 ███ |
| 30 | 3/6 ███ |
| 11 | 3/6 ███ |
| 52 | 2/6 ██ |
| 50 | 2/6 ██ |
| 71 | 2/6 ██ |
| 53 | 2/6 ██ |
| 01 | 2/6 ██ |
| 27 | 2/6 ██ |
| 33 | 2/6 ██ |
| 57 | 2/6 ██ |
| 65 | 2/6 ██ |
| 20 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
