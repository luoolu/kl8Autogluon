# KL8 Sparse Statistical Predictions — 2026-05-30

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1960 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 08 | 09 | 10 | 11 | 14 | 19 | 22 | 23 | 26 | 30 | 33 | 40 | 47 | 51 | 53 | 60 | 63 | 77 |
| **Theta_s20** | 02 | 06 | 08 | 09 | 11 | 14 | 19 | 22 | 23 | 26 | 30 | 33 | 47 | 51 | 53 | 57 | 60 | 63 | 66 | 77 |
| **Theta_s40** | 02 | 06 | 08 | 09 | 11 | 14 | 19 | 26 | 30 | 33 | 39 | 47 | 51 | 53 | 57 | 60 | 63 | 66 | 76 | 77 |
| **ETS_s20** | 02 | 06 | 08 | 09 | 11 | 14 | 19 | 22 | 23 | 26 | 30 | 33 | 47 | 51 | 53 | 57 | 60 | 63 | 66 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 16 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 72 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 26, 53
- **≥5/6 models**: (5 numbers) 02, 11, 26, 53, 57
- **≥4/6 models**: (17 numbers) 02, 06, 08, 09, 11, 14, 19, 26, 30, 33, 47, 51, 53, 57, 60, 63, 77
- **≥3/6 models**: (20 numbers) 02, 06, 08, 09, 11, 14, 19, 22, 23, 26, 30, 33, 47, 51, 53, 57, 60, 63, 66, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 26 | 6/6 ██████ |
| 11 | 5/6 █████ |
| 57 | 5/6 █████ |
| 14 | 4/6 ████ |
| 19 | 4/6 ████ |
| 06 | 4/6 ████ |
| 47 | 4/6 ████ |
| 60 | 4/6 ████ |
| 51 | 4/6 ████ |
| 08 | 4/6 ████ |
| 09 | 4/6 ████ |
| 30 | 4/6 ████ |
| 77 | 4/6 ████ |
| 63 | 4/6 ████ |
| 33 | 4/6 ████ |
| 22 | 3/6 ███ |
| 23 | 3/6 ███ |
| 66 | 3/6 ███ |
| 10 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 16 | 2/6 ██ |
| 58 | 2/6 ██ |
| 01 | 2/6 ██ |
| 65 | 2/6 ██ |
| 46 | 2/6 ██ |
| 25 | 2/6 ██ |
| 07 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
