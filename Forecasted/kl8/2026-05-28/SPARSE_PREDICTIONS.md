# KL8 Sparse Statistical Predictions — 2026-05-28

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1958 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 23 | 27 | 28 | 42 | 49 | 50 | 51 | 57 | 60 | 66 | 77 |
| **Theta_s20** | 08 | 09 | 14 | 16 | 17 | 18 | 19 | 27 | 28 | 33 | 38 | 39 | 42 | 50 | 51 | 57 | 60 | 63 | 66 | 77 |
| **Theta_s40** | 08 | 09 | 12 | 17 | 18 | 19 | 27 | 32 | 33 | 38 | 39 | 43 | 51 | 53 | 57 | 60 | 63 | 66 | 75 | 77 |
| **ETS_s20** | 08 | 09 | 14 | 16 | 17 | 18 | 19 | 27 | 28 | 33 | 38 | 39 | 42 | 50 | 51 | 57 | 60 | 63 | 66 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 57
- **≥5/6 models**: (3 numbers) 16, 27, 57
- **≥4/6 models**: (12 numbers) 08, 09, 16, 17, 18, 19, 27, 51, 57, 60, 66, 77
- **≥3/6 models**: (23 numbers) 08, 09, 13, 14, 16, 17, 18, 19, 20, 27, 28, 33, 38, 39, 42, 50, 51, 53, 57, 60, 63, 66, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 57 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 16 | 5/6 █████ |
| 08 | 4/6 ████ |
| 60 | 4/6 ████ |
| 66 | 4/6 ████ |
| 51 | 4/6 ████ |
| 77 | 4/6 ████ |
| 17 | 4/6 ████ |
| 09 | 4/6 ████ |
| 18 | 4/6 ████ |
| 19 | 4/6 ████ |
| 42 | 3/6 ███ |
| 13 | 3/6 ███ |
| 14 | 3/6 ███ |
| 20 | 3/6 ███ |
| 28 | 3/6 ███ |
| 50 | 3/6 ███ |
| 33 | 3/6 ███ |
| 39 | 3/6 ███ |
| 63 | 3/6 ███ |
| 38 | 3/6 ███ |
| 53 | 3/6 ███ |
| 71 | 2/6 ██ |
| 26 | 2/6 ██ |
| 65 | 2/6 ██ |
| 01 | 2/6 ██ |
| 46 | 2/6 ██ |
| 02 | 2/6 ██ |
| 58 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
