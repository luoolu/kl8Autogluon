# KL8 Sparse Statistical Predictions — 2026-09-13

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2066 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 06 | 09 | 15 | 21 | 27 | 31 | 34 | 36 | 37 | 39 | 43 | 44 | 48 | 53 | 55 | 63 | 65 | 68 | 77 |
| **Theta_s20** | 09 | 15 | 21 | 28 | 32 | 36 | 37 | 44 | 47 | 48 | 50 | 52 | 53 | 55 | 61 | 63 | 64 | 65 | 68 | 77 |
| **Theta_s40** | 09 | 15 | 17 | 20 | 21 | 28 | 32 | 36 | 37 | 44 | 47 | 48 | 51 | 53 | 55 | 61 | 63 | 65 | 68 | 77 |
| **ETS_s20** | 09 | 15 | 21 | 28 | 32 | 36 | 37 | 44 | 47 | 48 | 50 | 52 | 53 | 55 | 61 | 63 | 64 | 65 | 68 | 77 |
| **NPTS_s20** | 02 | 05 | 08 | 12 | 13 | 14 | 21 | 27 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 58 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 08 | 12 | 13 | 14 | 21 | 27 | 28 | 34 | 35 | 41 | 46 | 50 | 52 | 56 | 63 | 69 | 71 | 73 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 21
- **≥5/6 models**: (3 numbers) 21, 63, 77
- **≥4/6 models**: (16 numbers) 09, 15, 21, 28, 36, 37, 44, 48, 50, 52, 53, 55, 63, 65, 68, 77
- **≥3/6 models**: (21 numbers) 09, 15, 21, 27, 28, 32, 34, 36, 37, 44, 47, 48, 50, 52, 53, 55, 61, 63, 65, 68, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 21 | 6/6 ██████ |
| 63 | 5/6 █████ |
| 77 | 5/6 █████ |
| 55 | 4/6 ████ |
| 09 | 4/6 ████ |
| 36 | 4/6 ████ |
| 37 | 4/6 ████ |
| 65 | 4/6 ████ |
| 53 | 4/6 ████ |
| 44 | 4/6 ████ |
| 68 | 4/6 ████ |
| 15 | 4/6 ████ |
| 48 | 4/6 ████ |
| 50 | 4/6 ████ |
| 28 | 4/6 ████ |
| 52 | 4/6 ████ |
| 34 | 3/6 ███ |
| 27 | 3/6 ███ |
| 61 | 3/6 ███ |
| 32 | 3/6 ███ |
| 47 | 3/6 ███ |
| 64 | 2/6 ██ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 73 | 2/6 ██ |
| 02 | 2/6 ██ |
| 08 | 2/6 ██ |
| 56 | 2/6 ██ |
| 13 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
