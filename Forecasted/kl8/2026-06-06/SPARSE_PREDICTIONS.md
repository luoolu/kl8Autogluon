# KL8 Sparse Statistical Predictions — 2026-06-06

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1967 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 07 | 09 | 10 | 14 | 24 | 27 | 38 | 39 | 40 | 48 | 50 | 52 | 60 | 66 | 70 | 74 | 75 | 77 |
| **Theta_s20** | 02 | 04 | 09 | 10 | 11 | 14 | 19 | 27 | 30 | 33 | 38 | 39 | 40 | 50 | 53 | 60 | 63 | 66 | 75 | 77 |
| **Theta_s40** | 02 | 04 | 09 | 10 | 11 | 14 | 19 | 27 | 30 | 33 | 38 | 39 | 50 | 53 | 57 | 60 | 63 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 04 | 09 | 10 | 11 | 14 | 19 | 27 | 30 | 33 | 38 | 39 | 40 | 50 | 53 | 60 | 63 | 66 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 25 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 68 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 35 | 46 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 10, 27
- **≥5/6 models**: (5 numbers) 02, 10, 11, 27, 53
- **≥4/6 models**: (16 numbers) 02, 04, 09, 10, 11, 14, 27, 33, 38, 39, 50, 53, 60, 66, 75, 77
- **≥3/6 models**: (21 numbers) 02, 04, 09, 10, 11, 14, 19, 27, 30, 33, 38, 39, 40, 50, 53, 57, 60, 63, 66, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 53 | 5/6 █████ |
| 11 | 5/6 █████ |
| 50 | 4/6 ████ |
| 04 | 4/6 ████ |
| 38 | 4/6 ████ |
| 14 | 4/6 ████ |
| 77 | 4/6 ████ |
| 66 | 4/6 ████ |
| 39 | 4/6 ████ |
| 75 | 4/6 ████ |
| 60 | 4/6 ████ |
| 09 | 4/6 ████ |
| 33 | 4/6 ████ |
| 40 | 3/6 ███ |
| 30 | 3/6 ███ |
| 63 | 3/6 ███ |
| 19 | 3/6 ███ |
| 57 | 3/6 ███ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |
| 16 | 2/6 ██ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 80 | 2/6 ██ |
| 65 | 2/6 ██ |
| 35 | 2/6 ██ |
| 03 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
