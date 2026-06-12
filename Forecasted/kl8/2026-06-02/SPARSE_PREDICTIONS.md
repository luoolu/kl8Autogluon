# KL8 Sparse Statistical Predictions — 2026-06-02

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1963 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 21 | 23 | 26 | 35 | 39 | 40 | 48 | 53 | 57 | 64 | 65 | 75 | 77 |
| **Theta_s20** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 19 | 21 | 23 | 26 | 33 | 39 | 40 | 53 | 57 | 64 | 66 | 75 | 77 |
| **Theta_s40** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 19 | 23 | 26 | 33 | 39 | 40 | 53 | 57 | 64 | 66 | 75 | 76 | 77 |
| **ETS_s20** | 02 | 06 | 09 | 10 | 11 | 14 | 18 | 19 | 21 | 23 | 26 | 33 | 39 | 40 | 53 | 57 | 64 | 66 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (6 numbers) 02, 10, 11, 26, 53, 57
- **≥5/6 models**: (6 numbers) 02, 10, 11, 26, 53, 57
- **≥4/6 models**: (17 numbers) 02, 06, 09, 10, 11, 14, 18, 23, 26, 33, 39, 40, 53, 57, 64, 75, 77
- **≥3/6 models**: (22 numbers) 02, 06, 09, 10, 11, 14, 18, 19, 21, 23, 26, 33, 35, 39, 40, 53, 57, 64, 65, 66, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 10 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 26 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 14 | 4/6 ████ |
| 40 | 4/6 ████ |
| 06 | 4/6 ████ |
| 18 | 4/6 ████ |
| 75 | 4/6 ████ |
| 39 | 4/6 ████ |
| 09 | 4/6 ████ |
| 64 | 4/6 ████ |
| 77 | 4/6 ████ |
| 23 | 4/6 ████ |
| 33 | 4/6 ████ |
| 21 | 3/6 ███ |
| 65 | 3/6 ███ |
| 35 | 3/6 ███ |
| 19 | 3/6 ███ |
| 66 | 3/6 ███ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 16 | 2/6 ██ |
| 01 | 2/6 ██ |
| 80 | 2/6 ██ |
| 46 | 2/6 ██ |
| 20 | 2/6 ██ |
| 58 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
