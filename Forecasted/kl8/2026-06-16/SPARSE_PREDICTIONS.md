# KL8 Sparse Statistical Predictions — 2026-06-16

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1977 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 10 | 11 | 12 | 17 | 18 | 19 | 24 | 27 | 37 | 38 | 49 | 54 | 59 | 62 | 66 | 70 | 71 | 73 | 77 |
| **Theta_s20** | 02 | 07 | 10 | 11 | 12 | 17 | 18 | 19 | 24 | 27 | 37 | 38 | 49 | 54 | 59 | 62 | 66 | 70 | 71 | 77 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 17 | 18 | 19 | 24 | 27 | 30 | 37 | 38 | 49 | 54 | 59 | 62 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 07 | 10 | 11 | 12 | 17 | 18 | 19 | 24 | 27 | 37 | 38 | 49 | 54 | 59 | 62 | 66 | 70 | 71 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 45 | 50 | 53 | 54 | 57 | 65 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 07, 10, 11, 27
- **≥5/6 models**: (7 numbers) 02, 07, 10, 11, 27, 54, 71
- **≥4/6 models**: (19 numbers) 02, 07, 10, 11, 12, 17, 18, 19, 24, 27, 37, 38, 49, 54, 59, 62, 66, 71, 77
- **≥3/6 models**: (21 numbers) 02, 07, 10, 11, 12, 17, 18, 19, 24, 27, 37, 38, 49, 54, 59, 62, 66, 70, 71, 73, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 07 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 54 | 5/6 █████ |
| 71 | 5/6 █████ |
| 02 | 5/6 █████ |
| 17 | 4/6 ████ |
| 49 | 4/6 ████ |
| 12 | 4/6 ████ |
| 18 | 4/6 ████ |
| 62 | 4/6 ████ |
| 59 | 4/6 ████ |
| 66 | 4/6 ████ |
| 19 | 4/6 ████ |
| 77 | 4/6 ████ |
| 24 | 4/6 ████ |
| 37 | 4/6 ████ |
| 38 | 4/6 ████ |
| 73 | 3/6 ███ |
| 70 | 3/6 ███ |
| 53 | 2/6 ██ |
| 33 | 2/6 ██ |
| 57 | 2/6 ██ |
| 35 | 2/6 ██ |
| 80 | 2/6 ██ |
| 01 | 2/6 ██ |
| 20 | 2/6 ██ |
| 69 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
