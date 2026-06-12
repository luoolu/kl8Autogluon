# KL8 Sparse Statistical Predictions — 2026-05-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1959 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 08 | 11 | 14 | 17 | 19 | 33 | 42 | 47 | 51 | 53 | 56 | 57 | 60 | 62 | 63 | 66 | 76 | 77 |
| **Theta_s20** | 06 | 08 | 09 | 11 | 14 | 19 | 26 | 31 | 33 | 39 | 47 | 51 | 53 | 57 | 60 | 62 | 63 | 66 | 76 | 77 |
| **Theta_s40** | 08 | 09 | 11 | 14 | 18 | 19 | 26 | 33 | 38 | 39 | 43 | 51 | 53 | 57 | 60 | 62 | 63 | 66 | 76 | 77 |
| **ETS_s20** | 06 | 08 | 09 | 11 | 14 | 19 | 26 | 31 | 33 | 39 | 47 | 51 | 53 | 57 | 60 | 62 | 63 | 66 | 76 | 77 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 13 | 16 | 20 | 25 | 26 | 27 | 34 | 35 | 46 | 53 | 57 | 58 | 65 | 69 | 71 | 72 | 80 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 53, 57
- **≥5/6 models**: (3 numbers) 26, 53, 57
- **≥4/6 models**: (15 numbers) 08, 11, 14, 19, 26, 33, 51, 53, 57, 60, 62, 63, 66, 76, 77
- **≥3/6 models**: (20 numbers) 02, 06, 08, 09, 11, 14, 19, 26, 33, 39, 47, 51, 53, 57, 60, 62, 63, 66, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 26 | 5/6 █████ |
| 08 | 4/6 ████ |
| 77 | 4/6 ████ |
| 14 | 4/6 ████ |
| 19 | 4/6 ████ |
| 63 | 4/6 ████ |
| 33 | 4/6 ████ |
| 11 | 4/6 ████ |
| 60 | 4/6 ████ |
| 66 | 4/6 ████ |
| 51 | 4/6 ████ |
| 62 | 4/6 ████ |
| 76 | 4/6 ████ |
| 06 | 3/6 ███ |
| 47 | 3/6 ███ |
| 02 | 3/6 ███ |
| 09 | 3/6 ███ |
| 39 | 3/6 ███ |
| 31 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 65 | 2/6 ██ |
| 01 | 2/6 ██ |
| 16 | 2/6 ██ |
| 58 | 2/6 ██ |
| 46 | 2/6 ██ |
| 07 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
