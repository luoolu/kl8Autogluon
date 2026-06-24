# KL8 Sparse Statistical Predictions — 2026-06-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1981 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 05 | 06 | 12 | 23 | 26 | 27 | 38 | 39 | 44 | 47 | 49 | 56 | 58 | 60 | 66 | 69 | 71 | 77 |
| **Theta_s20** | 04 | 11 | 12 | 17 | 18 | 23 | 26 | 27 | 38 | 39 | 44 | 47 | 49 | 56 | 58 | 60 | 66 | 69 | 71 | 77 |
| **Theta_s40** | 02 | 04 | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 26 | 27 | 38 | 39 | 47 | 49 | 54 | 58 | 60 | 66 | 77 |
| **ETS_s20** | 04 | 11 | 12 | 17 | 18 | 23 | 26 | 27 | 38 | 39 | 44 | 47 | 49 | 56 | 58 | 60 | 66 | 69 | 71 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 27 | 33 | 35 | 48 | 53 | 54 | 57 | 63 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 53 | 54 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 27
- **≥5/6 models**: (5 numbers) 11, 26, 27, 69, 71
- **≥4/6 models**: (17 numbers) 02, 04, 11, 12, 23, 26, 27, 38, 39, 47, 49, 58, 60, 66, 69, 71, 77
- **≥3/6 models**: (24 numbers) 02, 04, 07, 10, 11, 12, 17, 18, 23, 26, 27, 38, 39, 44, 47, 49, 54, 56, 58, 60, 66, 69, 71, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 69 | 5/6 █████ |
| 26 | 5/6 █████ |
| 71 | 5/6 █████ |
| 11 | 5/6 █████ |
| 38 | 4/6 ████ |
| 58 | 4/6 ████ |
| 77 | 4/6 ████ |
| 12 | 4/6 ████ |
| 47 | 4/6 ████ |
| 49 | 4/6 ████ |
| 04 | 4/6 ████ |
| 60 | 4/6 ████ |
| 23 | 4/6 ████ |
| 39 | 4/6 ████ |
| 66 | 4/6 ████ |
| 02 | 4/6 ████ |
| 56 | 3/6 ███ |
| 44 | 3/6 ███ |
| 18 | 3/6 ███ |
| 17 | 3/6 ███ |
| 10 | 3/6 ███ |
| 07 | 3/6 ███ |
| 54 | 3/6 ███ |
| 33 | 2/6 ██ |
| 20 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 57 | 2/6 ██ |
| 01 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
