# KL8 Sparse Statistical Predictions — 2026-05-22

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1952 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 08 | 10 | 19 | 26 | 28 | 32 | 33 | 36 | 38 | 39 | 41 | 43 | 46 | 60 | 61 | 62 | 66 | 76 | 78 |
| **Theta_s20** | 07 | 19 | 26 | 28 | 31 | 32 | 33 | 36 | 38 | 39 | 41 | 43 | 46 | 60 | 61 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s40** | 12 | 26 | 28 | 31 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 53 | 57 | 61 | 62 | 63 | 66 | 71 | 76 | 78 |
| **ETS_s20** | 07 | 19 | 26 | 28 | 31 | 32 | 33 | 36 | 38 | 39 | 41 | 43 | 46 | 60 | 61 | 62 | 63 | 66 | 76 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 12 | 13 | 25 | 26 | 27 | 34 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |
| **NPTS_s40** | 02 | 03 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 65 | 68 | 69 | 71 | 72 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 26, 46
- **≥5/6 models**: (3 numbers) 07, 26, 46
- **≥4/6 models**: (14 numbers) 07, 26, 28, 33, 36, 38, 39, 43, 46, 61, 62, 66, 76, 78
- **≥3/6 models**: (24 numbers) 07, 12, 19, 26, 28, 31, 32, 33, 36, 38, 39, 41, 43, 46, 53, 57, 60, 61, 62, 63, 66, 71, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 46 | 6/6 ██████ |
| 26 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 43 | 4/6 ████ |
| 33 | 4/6 ████ |
| 28 | 4/6 ████ |
| 38 | 4/6 ████ |
| 39 | 4/6 ████ |
| 36 | 4/6 ████ |
| 62 | 4/6 ████ |
| 61 | 4/6 ████ |
| 76 | 4/6 ████ |
| 78 | 4/6 ████ |
| 66 | 4/6 ████ |
| 32 | 3/6 ███ |
| 60 | 3/6 ███ |
| 19 | 3/6 ███ |
| 41 | 3/6 ███ |
| 63 | 3/6 ███ |
| 31 | 3/6 ███ |
| 57 | 3/6 ███ |
| 53 | 3/6 ███ |
| 71 | 3/6 ███ |
| 12 | 3/6 ███ |
| 02 | 2/6 ██ |
| 27 | 2/6 ██ |
| 65 | 2/6 ██ |
| 80 | 2/6 ██ |
| 69 | 2/6 ██ |
| 25 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
