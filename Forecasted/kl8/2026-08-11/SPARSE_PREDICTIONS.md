# KL8 Sparse Statistical Predictions — 2026-08-11

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2033 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 08 | 10 | 12 | 14 | 15 | 16 | 23 | 24 | 35 | 37 | 45 | 47 | 51 | 53 | 60 | 74 | 77 | 78 | 79 |
| **Theta_s20** | 02 | 04 | 10 | 12 | 14 | 15 | 16 | 17 | 24 | 32 | 37 | 42 | 45 | 47 | 51 | 53 | 60 | 74 | 77 | 78 |
| **Theta_s40** | 02 | 04 | 10 | 12 | 14 | 15 | 17 | 24 | 27 | 32 | 35 | 37 | 42 | 45 | 46 | 51 | 53 | 59 | 74 | 77 |
| **ETS_s20** | 02 | 04 | 10 | 12 | 14 | 15 | 16 | 17 | 24 | 32 | 37 | 42 | 45 | 47 | 51 | 53 | 60 | 74 | 77 | 78 |
| **NPTS_s20** | 02 | 05 | 07 | 08 | 12 | 14 | 15 | 27 | 28 | 32 | 35 | 39 | 46 | 50 | 54 | 56 | 63 | 69 | 71 | 74 |
| **NPTS_s40** | 02 | 05 | 07 | 12 | 14 | 15 | 21 | 27 | 28 | 32 | 35 | 39 | 46 | 50 | 54 | 56 | 63 | 69 | 71 | 74 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 14, 15, 74
- **≥5/6 models**: (6 numbers) 02, 12, 14, 15, 32, 74
- **≥4/6 models**: (15 numbers) 02, 04, 10, 12, 14, 15, 24, 32, 35, 37, 45, 51, 53, 74, 77
- **≥3/6 models**: (23 numbers) 02, 04, 10, 12, 14, 15, 16, 17, 24, 27, 32, 35, 37, 42, 45, 46, 47, 51, 53, 60, 74, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 14 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 74 | 6/6 ██████ |
| 15 | 6/6 ██████ |
| 32 | 5/6 █████ |
| 02 | 5/6 █████ |
| 37 | 4/6 ████ |
| 45 | 4/6 ████ |
| 10 | 4/6 ████ |
| 77 | 4/6 ████ |
| 04 | 4/6 ████ |
| 51 | 4/6 ████ |
| 24 | 4/6 ████ |
| 53 | 4/6 ████ |
| 35 | 4/6 ████ |
| 60 | 3/6 ███ |
| 78 | 3/6 ███ |
| 47 | 3/6 ███ |
| 16 | 3/6 ███ |
| 42 | 3/6 ███ |
| 17 | 3/6 ███ |
| 27 | 3/6 ███ |
| 46 | 3/6 ███ |
| 08 | 2/6 ██ |
| 56 | 2/6 ██ |
| 71 | 2/6 ██ |
| 50 | 2/6 ██ |
| 69 | 2/6 ██ |
| 28 | 2/6 ██ |
| 54 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
