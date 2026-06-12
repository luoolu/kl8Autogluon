# KL8 Sparse Statistical Predictions — 2026-05-23

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1953 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 08 | 09 | 11 | 12 | 18 | 19 | 28 | 32 | 33 | 36 | 38 | 39 | 43 | 53 | 57 | 62 | 63 | 77 | 78 |
| **Theta_s20** | 08 | 09 | 11 | 12 | 19 | 28 | 32 | 33 | 36 | 38 | 39 | 43 | 46 | 53 | 57 | 61 | 63 | 76 | 77 | 78 |
| **Theta_s40** | 09 | 11 | 12 | 19 | 32 | 33 | 36 | 38 | 39 | 43 | 45 | 46 | 53 | 57 | 61 | 63 | 66 | 76 | 77 | 78 |
| **ETS_s20** | 08 | 09 | 11 | 12 | 19 | 28 | 32 | 33 | 36 | 38 | 39 | 43 | 46 | 53 | 57 | 61 | 63 | 76 | 77 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 07 | 12 | 13 | 16 | 25 | 26 | 27 | 34 | 35 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |
| **NPTS_s40** | 02 | 03 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 50 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 12, 53, 57
- **≥5/6 models**: (3 numbers) 12, 53, 57
- **≥4/6 models**: (16 numbers) 09, 11, 12, 19, 32, 33, 36, 38, 39, 43, 46, 53, 57, 63, 77, 78
- **≥3/6 models**: (21 numbers) 07, 08, 09, 11, 12, 19, 28, 32, 33, 36, 38, 39, 43, 46, 53, 57, 61, 63, 76, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 53 | 6/6 ██████ |
| 38 | 4/6 ████ |
| 43 | 4/6 ████ |
| 32 | 4/6 ████ |
| 78 | 4/6 ████ |
| 33 | 4/6 ████ |
| 19 | 4/6 ████ |
| 63 | 4/6 ████ |
| 09 | 4/6 ████ |
| 39 | 4/6 ████ |
| 11 | 4/6 ████ |
| 36 | 4/6 ████ |
| 77 | 4/6 ████ |
| 46 | 4/6 ████ |
| 28 | 3/6 ███ |
| 08 | 3/6 ███ |
| 07 | 3/6 ███ |
| 61 | 3/6 ███ |
| 76 | 3/6 ███ |
| 26 | 2/6 ██ |
| 02 | 2/6 ██ |
| 27 | 2/6 ██ |
| 80 | 2/6 ██ |
| 68 | 2/6 ██ |
| 69 | 2/6 ██ |
| 03 | 2/6 ██ |
| 71 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
