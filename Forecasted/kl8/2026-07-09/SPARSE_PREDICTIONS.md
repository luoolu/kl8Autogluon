# KL8 Sparse Statistical Predictions — 2026-07-09

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2000 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 10 | 12 | 15 | 16 | 19 | 20 | 27 | 33 | 35 | 39 | 44 | 46 | 49 | 54 | 59 | 61 | 62 | 72 | 73 | 80 |
| **Theta_s20** | 12 | 16 | 19 | 20 | 21 | 27 | 30 | 33 | 35 | 39 | 44 | 49 | 54 | 61 | 62 | 72 | 73 | 76 | 77 | 80 |
| **Theta_s40** | 08 | 11 | 12 | 16 | 19 | 26 | 27 | 30 | 33 | 35 | 38 | 39 | 44 | 49 | 54 | 61 | 62 | 73 | 76 | 77 |
| **ETS_s20** | 12 | 16 | 19 | 20 | 21 | 27 | 30 | 33 | 35 | 39 | 44 | 49 | 54 | 61 | 62 | 72 | 73 | 76 | 77 | 80 |
| **NPTS_s20** | 02 | 11 | 12 | 14 | 20 | 21 | 26 | 27 | 33 | 34 | 35 | 37 | 41 | 45 | 46 | 53 | 63 | 64 | 68 | 71 |
| **NPTS_s40** | 02 | 07 | 11 | 12 | 13 | 20 | 26 | 27 | 33 | 34 | 35 | 37 | 41 | 46 | 50 | 53 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 12, 27, 33, 35
- **≥5/6 models**: (6 numbers) 12, 20, 27, 33, 35, 73
- **≥4/6 models**: (15 numbers) 12, 16, 19, 20, 27, 33, 35, 39, 44, 49, 54, 61, 62, 73, 80
- **≥3/6 models**: (23 numbers) 11, 12, 16, 19, 20, 21, 26, 27, 30, 33, 35, 39, 44, 46, 49, 54, 61, 62, 72, 73, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 73 | 5/6 █████ |
| 20 | 5/6 █████ |
| 49 | 4/6 ████ |
| 54 | 4/6 ████ |
| 61 | 4/6 ████ |
| 19 | 4/6 ████ |
| 62 | 4/6 ████ |
| 80 | 4/6 ████ |
| 39 | 4/6 ████ |
| 16 | 4/6 ████ |
| 44 | 4/6 ████ |
| 72 | 3/6 ███ |
| 46 | 3/6 ███ |
| 30 | 3/6 ███ |
| 76 | 3/6 ███ |
| 21 | 3/6 ███ |
| 77 | 3/6 ███ |
| 11 | 3/6 ███ |
| 26 | 3/6 ███ |
| 71 | 2/6 ██ |
| 68 | 2/6 ██ |
| 02 | 2/6 ██ |
| 53 | 2/6 ██ |
| 41 | 2/6 ██ |
| 34 | 2/6 ██ |
| 37 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
