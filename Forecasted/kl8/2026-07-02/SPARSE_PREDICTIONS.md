# KL8 Sparse Statistical Predictions — 2026-07-02

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1993 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 06 | 08 | 11 | 16 | 17 | 20 | 25 | 26 | 31 | 33 | 37 | 39 | 41 | 44 | 46 | 55 | 61 | 63 | 66 |
| **Theta_s20** | 02 | 04 | 08 | 11 | 16 | 17 | 20 | 24 | 25 | 31 | 33 | 35 | 37 | 39 | 41 | 44 | 55 | 61 | 63 | 66 |
| **Theta_s40** | 02 | 08 | 11 | 12 | 16 | 17 | 24 | 27 | 30 | 31 | 33 | 35 | 37 | 38 | 39 | 41 | 44 | 61 | 63 | 66 |
| **ETS_s20** | 02 | 04 | 08 | 11 | 16 | 17 | 20 | 24 | 25 | 31 | 33 | 35 | 37 | 39 | 41 | 44 | 55 | 61 | 63 | 66 |
| **NPTS_s20** | 02 | 07 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 37 | 41 | 46 | 53 | 57 | 58 | 68 | 71 | 73 | 76 | 80 |
| **NPTS_s40** | 01 | 02 | 07 | 10 | 11 | 13 | 20 | 26 | 27 | 33 | 35 | 37 | 46 | 53 | 57 | 58 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 11, 33, 37
- **≥5/6 models**: (7 numbers) 02, 11, 20, 33, 35, 37, 41
- **≥4/6 models**: (16 numbers) 02, 08, 11, 16, 17, 20, 31, 33, 35, 37, 39, 41, 44, 61, 63, 66
- **≥3/6 models**: (23 numbers) 02, 04, 08, 11, 16, 17, 20, 24, 25, 26, 27, 31, 33, 35, 37, 39, 41, 44, 46, 55, 61, 63, 66


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 33 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 37 | 6/6 ██████ |
| 20 | 5/6 █████ |
| 41 | 5/6 █████ |
| 02 | 5/6 █████ |
| 35 | 5/6 █████ |
| 16 | 4/6 ████ |
| 61 | 4/6 ████ |
| 44 | 4/6 ████ |
| 31 | 4/6 ████ |
| 63 | 4/6 ████ |
| 66 | 4/6 ████ |
| 39 | 4/6 ████ |
| 17 | 4/6 ████ |
| 08 | 4/6 ████ |
| 55 | 3/6 ███ |
| 25 | 3/6 ███ |
| 26 | 3/6 ███ |
| 04 | 3/6 ███ |
| 46 | 3/6 ███ |
| 24 | 3/6 ███ |
| 27 | 3/6 ███ |
| 71 | 2/6 ██ |
| 80 | 2/6 ██ |
| 73 | 2/6 ██ |
| 53 | 2/6 ██ |
| 68 | 2/6 ██ |
| 58 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
