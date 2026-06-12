# KL8 Sparse Statistical Predictions — 2026-06-03

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1964 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 10 | 11 | 14 | 18 | 23 | 30 | 31 | 38 | 39 | 40 | 41 | 47 | 48 | 51 | 52 | 53 | 57 | 60 |
| **Theta_s20** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 23 | 26 | 30 | 31 | 38 | 39 | 40 | 41 | 47 | 51 | 53 | 57 | 60 |
| **Theta_s40** | 02 | 09 | 10 | 11 | 14 | 18 | 23 | 26 | 31 | 33 | 38 | 39 | 51 | 53 | 57 | 60 | 63 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 23 | 26 | 30 | 31 | 38 | 39 | 40 | 41 | 47 | 51 | 53 | 57 | 60 |
| **NPTS_s20** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 58 | 65 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 10, 11, 53, 57
- **≥5/6 models**: (6 numbers) 02, 10, 11, 26, 53, 57
- **≥4/6 models**: (14 numbers) 02, 10, 11, 14, 18, 23, 26, 31, 38, 39, 51, 53, 57, 60
- **≥3/6 models**: (20 numbers) 02, 06, 09, 10, 11, 14, 18, 23, 26, 30, 31, 38, 39, 40, 41, 47, 51, 53, 57, 60


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 26 | 5/6 █████ |
| 14 | 4/6 ████ |
| 39 | 4/6 ████ |
| 23 | 4/6 ████ |
| 31 | 4/6 ████ |
| 60 | 4/6 ████ |
| 51 | 4/6 ████ |
| 38 | 4/6 ████ |
| 18 | 4/6 ████ |
| 41 | 3/6 ███ |
| 47 | 3/6 ███ |
| 40 | 3/6 ███ |
| 30 | 3/6 ███ |
| 06 | 3/6 ███ |
| 09 | 3/6 ███ |
| 33 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |
| 16 | 2/6 ██ |
| 80 | 2/6 ██ |
| 13 | 2/6 ██ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 58 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
