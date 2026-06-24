# KL8 Sparse Statistical Predictions — 2026-06-25

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1986 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 09 | 12 | 13 | 30 | 35 | 38 | 39 | 42 | 46 | 49 | 56 | 57 | 58 | 60 | 63 | 69 | 71 | 74 | 76 |
| **Theta_s20** | 01 | 02 | 09 | 12 | 18 | 30 | 35 | 37 | 38 | 39 | 49 | 56 | 57 | 58 | 60 | 63 | 69 | 71 | 74 | 76 |
| **Theta_s40** | 01 | 02 | 11 | 12 | 18 | 30 | 35 | 37 | 38 | 39 | 49 | 50 | 57 | 58 | 60 | 66 | 69 | 71 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 09 | 12 | 18 | 30 | 35 | 37 | 38 | 39 | 49 | 56 | 57 | 58 | 60 | 63 | 69 | 71 | 74 | 76 |
| **NPTS_s20** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 68 | 71 | 73 | 74 | 76 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 46 | 53 | 54 | 57 | 68 | 71 | 73 | 74 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 01, 35, 57, 71
- **≥5/6 models**: (7 numbers) 01, 02, 35, 57, 71, 74, 76
- **≥4/6 models**: (15 numbers) 01, 02, 12, 30, 35, 38, 39, 49, 57, 58, 60, 69, 71, 74, 76
- **≥3/6 models**: (23 numbers) 01, 02, 09, 11, 12, 13, 18, 30, 35, 37, 38, 39, 46, 49, 56, 57, 58, 60, 63, 69, 71, 74, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 01 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 57 | 6/6 ██████ |
| 71 | 6/6 ██████ |
| 76 | 5/6 █████ |
| 74 | 5/6 █████ |
| 02 | 5/6 █████ |
| 39 | 4/6 ████ |
| 69 | 4/6 ████ |
| 58 | 4/6 ████ |
| 49 | 4/6 ████ |
| 60 | 4/6 ████ |
| 30 | 4/6 ████ |
| 12 | 4/6 ████ |
| 38 | 4/6 ████ |
| 09 | 3/6 ███ |
| 56 | 3/6 ███ |
| 46 | 3/6 ███ |
| 13 | 3/6 ███ |
| 63 | 3/6 ███ |
| 18 | 3/6 ███ |
| 37 | 3/6 ███ |
| 11 | 3/6 ███ |
| 73 | 2/6 ██ |
| 20 | 2/6 ██ |
| 27 | 2/6 ██ |
| 53 | 2/6 ██ |
| 54 | 2/6 ██ |
| 80 | 2/6 ██ |
| 10 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
