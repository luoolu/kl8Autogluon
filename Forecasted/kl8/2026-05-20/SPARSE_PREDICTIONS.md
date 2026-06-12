# KL8 Sparse Statistical Predictions — 2026-05-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1950 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 09 | 11 | 12 | 17 | 28 | 33 | 36 | 38 | 39 | 43 | 45 | 47 | 51 | 57 | 60 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s20** | 09 | 12 | 17 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 47 | 51 | 54 | 57 | 60 | 61 | 63 | 66 | 76 | 78 |
| **Theta_s40** | 12 | 17 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 53 | 54 | 57 | 60 | 61 | 63 | 66 | 75 | 76 | 77 | 78 |
| **ETS_s20** | 09 | 12 | 17 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 47 | 51 | 54 | 57 | 60 | 61 | 63 | 66 | 76 | 78 |
| **NPTS_s20** | 02 | 03 | 07 | 12 | 13 | 20 | 26 | 27 | 34 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 72 | 80 |
| **NPTS_s40** | 02 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 72 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 12, 57
- **≥5/6 models**: (3 numbers) 12, 46, 57
- **≥4/6 models**: (15 numbers) 12, 17, 33, 36, 38, 39, 43, 45, 46, 57, 60, 63, 66, 76, 78
- **≥3/6 models**: (21 numbers) 09, 12, 17, 33, 36, 38, 39, 43, 45, 46, 47, 51, 53, 54, 57, 60, 61, 63, 66, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 46 | 5/6 █████ |
| 43 | 4/6 ████ |
| 76 | 4/6 ████ |
| 78 | 4/6 ████ |
| 60 | 4/6 ████ |
| 38 | 4/6 ████ |
| 66 | 4/6 ████ |
| 63 | 4/6 ████ |
| 39 | 4/6 ████ |
| 17 | 4/6 ████ |
| 33 | 4/6 ████ |
| 36 | 4/6 ████ |
| 45 | 4/6 ████ |
| 47 | 3/6 ███ |
| 51 | 3/6 ███ |
| 09 | 3/6 ███ |
| 61 | 3/6 ███ |
| 54 | 3/6 ███ |
| 53 | 3/6 ███ |
| 26 | 2/6 ██ |
| 65 | 2/6 ██ |
| 68 | 2/6 ██ |
| 02 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 35 | 2/6 ██ |
| 69 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
