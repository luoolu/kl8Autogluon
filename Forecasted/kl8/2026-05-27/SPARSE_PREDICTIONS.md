# KL8 Sparse Statistical Predictions — 2026-05-27

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1957 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 06 | 08 | 11 | 19 | 20 | 24 | 27 | 29 | 32 | 33 | 42 | 49 | 50 | 51 | 57 | 59 | 60 | 64 | 66 | 75 |
| **Theta_s20** | 08 | 09 | 11 | 12 | 19 | 20 | 27 | 32 | 33 | 38 | 42 | 43 | 49 | 50 | 51 | 57 | 60 | 64 | 66 | 75 |
| **Theta_s40** | 11 | 12 | 19 | 27 | 32 | 33 | 38 | 39 | 42 | 43 | 45 | 50 | 51 | 57 | 60 | 66 | 75 | 76 | 77 | 78 |
| **ETS_s20** | 08 | 09 | 11 | 12 | 19 | 20 | 27 | 32 | 33 | 38 | 42 | 43 | 49 | 50 | 51 | 57 | 60 | 64 | 66 | 75 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 13 | 16 | 25 | 26 | 27 | 34 | 35 | 41 | 46 | 53 | 57 | 65 | 69 | 71 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 57
- **≥5/6 models**: (2 numbers) 27, 57
- **≥4/6 models**: (14 numbers) 11, 12, 19, 20, 27, 32, 33, 42, 50, 51, 57, 60, 66, 75
- **≥3/6 models**: (19 numbers) 08, 11, 12, 19, 20, 27, 32, 33, 38, 42, 43, 49, 50, 51, 57, 60, 64, 66, 75


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 57 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 60 | 4/6 ████ |
| 51 | 4/6 ████ |
| 42 | 4/6 ████ |
| 20 | 4/6 ████ |
| 50 | 4/6 ████ |
| 19 | 4/6 ████ |
| 33 | 4/6 ████ |
| 75 | 4/6 ████ |
| 11 | 4/6 ████ |
| 32 | 4/6 ████ |
| 66 | 4/6 ████ |
| 12 | 4/6 ████ |
| 49 | 3/6 ███ |
| 64 | 3/6 ███ |
| 08 | 3/6 ███ |
| 38 | 3/6 ███ |
| 43 | 3/6 ███ |
| 09 | 2/6 ██ |
| 71 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 65 | 2/6 ██ |
| 01 | 2/6 ██ |
| 07 | 2/6 ██ |
| 25 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
