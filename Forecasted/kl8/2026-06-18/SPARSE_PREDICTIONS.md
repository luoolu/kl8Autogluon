# KL8 Sparse Statistical Predictions — 2026-06-18

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1979 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 11 | 12 | 17 | 18 | 23 | 29 | 37 | 38 | 42 | 44 | 45 | 49 | 51 | 54 | 63 | 65 | 69 | 71 | 77 |
| **Theta_s20** | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 27 | 29 | 37 | 38 | 44 | 49 | 51 | 54 | 59 | 62 | 63 | 66 | 77 |
| **Theta_s40** | 02 | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 27 | 37 | 38 | 39 | 49 | 51 | 54 | 57 | 63 | 66 | 75 | 77 |
| **ETS_s20** | 07 | 10 | 11 | 12 | 17 | 18 | 23 | 27 | 29 | 37 | 38 | 44 | 49 | 51 | 54 | 59 | 62 | 63 | 66 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 45 | 48 | 53 | 54 | 57 | 65 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 25 | 26 | 27 | 33 | 35 | 53 | 54 | 57 | 65 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 07, 11, 54
- **≥5/6 models**: (5 numbers) 07, 10, 11, 27, 54
- **≥4/6 models**: (15 numbers) 07, 10, 11, 12, 17, 18, 23, 27, 37, 38, 49, 51, 54, 63, 77
- **≥3/6 models**: (23 numbers) 02, 07, 10, 11, 12, 17, 18, 23, 27, 29, 37, 38, 44, 49, 51, 54, 57, 63, 65, 66, 69, 71, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 11 | 6/6 ██████ |
| 54 | 6/6 ██████ |
| 07 | 6/6 ██████ |
| 10 | 5/6 █████ |
| 27 | 5/6 █████ |
| 49 | 4/6 ████ |
| 77 | 4/6 ████ |
| 38 | 4/6 ████ |
| 12 | 4/6 ████ |
| 18 | 4/6 ████ |
| 17 | 4/6 ████ |
| 51 | 4/6 ████ |
| 37 | 4/6 ████ |
| 63 | 4/6 ████ |
| 23 | 4/6 ████ |
| 29 | 3/6 ███ |
| 69 | 3/6 ███ |
| 65 | 3/6 ███ |
| 44 | 3/6 ███ |
| 71 | 3/6 ███ |
| 66 | 3/6 ███ |
| 57 | 3/6 ███ |
| 02 | 3/6 ███ |
| 45 | 2/6 ██ |
| 59 | 2/6 ██ |
| 62 | 2/6 ██ |
| 35 | 2/6 ██ |
| 53 | 2/6 ██ |
| 20 | 2/6 ██ |
| 80 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
