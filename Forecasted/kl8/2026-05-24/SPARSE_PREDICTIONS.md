# KL8 Sparse Statistical Predictions — 2026-05-24

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1954 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 16 | 18 | 19 | 21 | 26 | 28 | 29 | 32 | 33 | 38 | 43 | 60 | 62 | 63 | 66 | 73 | 76 | 78 |
| **Theta_s20** | 09 | 16 | 18 | 19 | 26 | 28 | 32 | 33 | 36 | 38 | 39 | 43 | 57 | 60 | 61 | 62 | 63 | 66 | 76 | 78 |
| **Theta_s40** | 09 | 12 | 18 | 19 | 26 | 32 | 33 | 36 | 38 | 39 | 43 | 46 | 53 | 57 | 61 | 62 | 63 | 66 | 76 | 78 |
| **ETS_s20** | 09 | 16 | 18 | 19 | 26 | 28 | 32 | 33 | 36 | 38 | 39 | 43 | 57 | 60 | 61 | 62 | 63 | 66 | 76 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 10 | 12 | 13 | 16 | 25 | 26 | 27 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 80 |
| **NPTS_s40** | 02 | 07 | 12 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 26
- **≥5/6 models**: (3 numbers) 16, 26, 57
- **≥4/6 models**: (15 numbers) 09, 16, 18, 19, 26, 32, 33, 38, 43, 57, 62, 63, 66, 76, 78
- **≥3/6 models**: (23 numbers) 09, 12, 16, 18, 19, 26, 28, 32, 33, 36, 38, 39, 43, 46, 53, 57, 60, 61, 62, 63, 66, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 26 | 6/6 ██████ |
| 16 | 5/6 █████ |
| 57 | 5/6 █████ |
| 19 | 4/6 ████ |
| 09 | 4/6 ████ |
| 38 | 4/6 ████ |
| 18 | 4/6 ████ |
| 62 | 4/6 ████ |
| 76 | 4/6 ████ |
| 43 | 4/6 ████ |
| 32 | 4/6 ████ |
| 78 | 4/6 ████ |
| 66 | 4/6 ████ |
| 33 | 4/6 ████ |
| 63 | 4/6 ████ |
| 60 | 3/6 ███ |
| 28 | 3/6 ███ |
| 39 | 3/6 ███ |
| 36 | 3/6 ███ |
| 61 | 3/6 ███ |
| 46 | 3/6 ███ |
| 53 | 3/6 ███ |
| 12 | 3/6 ███ |
| 27 | 2/6 ██ |
| 35 | 2/6 ██ |
| 80 | 2/6 ██ |
| 02 | 2/6 ██ |
| 50 | 2/6 ██ |
| 68 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
