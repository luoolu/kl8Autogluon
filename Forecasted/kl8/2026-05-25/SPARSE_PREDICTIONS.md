# KL8 Sparse Statistical Predictions — 2026-05-25

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1955 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 06 | 09 | 12 | 16 | 18 | 19 | 21 | 27 | 30 | 31 | 32 | 38 | 43 | 51 | 57 | 60 | 62 | 66 | 71 | 76 |
| **Theta_s20** | 09 | 12 | 18 | 19 | 21 | 26 | 27 | 31 | 32 | 33 | 38 | 39 | 43 | 57 | 60 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s40** | 09 | 12 | 18 | 19 | 26 | 27 | 32 | 33 | 36 | 38 | 39 | 43 | 46 | 57 | 61 | 62 | 66 | 71 | 76 | 78 |
| **ETS_s20** | 09 | 12 | 18 | 19 | 21 | 26 | 27 | 31 | 32 | 33 | 38 | 39 | 43 | 57 | 60 | 62 | 63 | 66 | 76 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 12 | 13 | 16 | 26 | 27 | 34 | 35 | 41 | 46 | 53 | 57 | 65 | 68 | 69 | 71 |
| **NPTS_s40** | 02 | 03 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 12, 27, 57
- **≥5/6 models**: (4 numbers) 12, 26, 27, 57
- **≥4/6 models**: (14 numbers) 09, 12, 18, 19, 26, 27, 32, 38, 43, 57, 62, 66, 71, 76
- **≥3/6 models**: (21 numbers) 09, 12, 18, 19, 21, 26, 27, 31, 32, 33, 38, 39, 43, 46, 57, 60, 62, 66, 71, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 26 | 5/6 █████ |
| 19 | 4/6 ████ |
| 32 | 4/6 ████ |
| 66 | 4/6 ████ |
| 09 | 4/6 ████ |
| 38 | 4/6 ████ |
| 18 | 4/6 ████ |
| 62 | 4/6 ████ |
| 76 | 4/6 ████ |
| 43 | 4/6 ████ |
| 71 | 4/6 ████ |
| 21 | 3/6 ███ |
| 60 | 3/6 ███ |
| 31 | 3/6 ███ |
| 78 | 3/6 ███ |
| 33 | 3/6 ███ |
| 39 | 3/6 ███ |
| 46 | 3/6 ███ |
| 16 | 2/6 ██ |
| 63 | 2/6 ██ |
| 35 | 2/6 ██ |
| 53 | 2/6 ██ |
| 69 | 2/6 ██ |
| 02 | 2/6 ██ |
| 13 | 2/6 ██ |
| 03 | 2/6 ██ |
| 68 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
