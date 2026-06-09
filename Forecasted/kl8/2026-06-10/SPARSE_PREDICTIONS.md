# KL8 Sparse Statistical Predictions — 2026-06-10

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1971 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 07 | 10 | 12 | 17 | 18 | 23 | 24 | 27 | 30 | 38 | 43 | 50 | 54 | 62 | 70 | 74 | 77 | 79 |
| **Theta_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 18 | 23 | 24 | 27 | 30 | 38 | 50 | 54 | 60 | 62 | 74 | 75 | 77 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 14 | 18 | 23 | 27 | 30 | 33 | 38 | 39 | 50 | 53 | 54 | 57 | 60 | 75 | 77 |
| **ETS_s20** | 02 | 04 | 07 | 10 | 11 | 12 | 14 | 18 | 23 | 24 | 27 | 30 | 38 | 50 | 54 | 60 | 62 | 74 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 12 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 53 | 57 | 65 | 71 | 73 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 10, 27
- **≥5/6 models**: (6 numbers) 02, 07, 10, 11, 12, 27
- **≥4/6 models**: (13 numbers) 02, 07, 10, 11, 12, 18, 23, 27, 30, 38, 50, 54, 77
- **≥3/6 models**: (23 numbers) 02, 04, 07, 10, 11, 12, 14, 18, 23, 24, 27, 30, 33, 38, 50, 53, 54, 57, 60, 62, 74, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 10 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 12 | 5/6 █████ |
| 11 | 5/6 █████ |
| 77 | 4/6 ████ |
| 38 | 4/6 ████ |
| 54 | 4/6 ████ |
| 23 | 4/6 ████ |
| 30 | 4/6 ████ |
| 18 | 4/6 ████ |
| 50 | 4/6 ████ |
| 62 | 3/6 ███ |
| 74 | 3/6 ███ |
| 24 | 3/6 ███ |
| 04 | 3/6 ███ |
| 14 | 3/6 ███ |
| 75 | 3/6 ███ |
| 60 | 3/6 ███ |
| 53 | 3/6 ███ |
| 33 | 3/6 ███ |
| 57 | 3/6 ███ |
| 79 | 2/6 ██ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |
| 65 | 2/6 ██ |
| 80 | 2/6 ██ |
| 20 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
