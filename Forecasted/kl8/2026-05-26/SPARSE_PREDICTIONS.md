# KL8 Sparse Statistical Predictions — 2026-05-26

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1956 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 12 | 13 | 19 | 20 | 21 | 27 | 29 | 32 | 37 | 38 | 42 | 49 | 51 | 57 | 59 | 60 | 66 | 77 |
| **Theta_s20** | 08 | 09 | 12 | 19 | 27 | 29 | 32 | 33 | 38 | 39 | 42 | 43 | 51 | 57 | 60 | 62 | 66 | 76 | 77 | 78 |
| **Theta_s40** | 09 | 12 | 18 | 19 | 26 | 27 | 29 | 32 | 33 | 38 | 39 | 43 | 51 | 57 | 60 | 62 | 66 | 76 | 77 | 78 |
| **ETS_s20** | 08 | 09 | 12 | 19 | 27 | 29 | 32 | 33 | 38 | 39 | 42 | 43 | 51 | 57 | 60 | 62 | 66 | 76 | 77 | 78 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 13 | 16 | 25 | 26 | 27 | 34 | 35 | 41 | 46 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |
| **NPTS_s40** | 02 | 03 | 07 | 12 | 13 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 57
- **≥5/6 models**: (3 numbers) 12, 27, 57
- **≥4/6 models**: (12 numbers) 09, 12, 19, 27, 29, 32, 38, 51, 57, 60, 66, 77
- **≥3/6 models**: (22 numbers) 08, 09, 12, 13, 19, 26, 27, 29, 32, 33, 38, 39, 42, 43, 51, 57, 60, 62, 66, 76, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 57 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 12 | 5/6 █████ |
| 19 | 4/6 ████ |
| 60 | 4/6 ████ |
| 51 | 4/6 ████ |
| 32 | 4/6 ████ |
| 66 | 4/6 ████ |
| 29 | 4/6 ████ |
| 77 | 4/6 ████ |
| 09 | 4/6 ████ |
| 38 | 4/6 ████ |
| 42 | 3/6 ███ |
| 08 | 3/6 ███ |
| 13 | 3/6 ███ |
| 43 | 3/6 ███ |
| 78 | 3/6 ███ |
| 76 | 3/6 ███ |
| 33 | 3/6 ███ |
| 39 | 3/6 ███ |
| 62 | 3/6 ███ |
| 26 | 3/6 ███ |
| 20 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 65 | 2/6 ██ |
| 71 | 2/6 ██ |
| 02 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
