# KL8 Sparse Statistical Predictions — 2026-10-07

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2086 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 09 | 13 | 23 | 24 | 25 | 31 | 33 | 34 | 35 | 37 | 42 | 50 | 51 | 54 | 62 | 73 | 77 | 78 | 80 |
| **Theta_s20** | 02 | 07 | 09 | 13 | 23 | 24 | 31 | 33 | 35 | 37 | 42 | 50 | 51 | 54 | 61 | 62 | 72 | 73 | 78 | 80 |
| **Theta_s40** | 02 | 07 | 09 | 13 | 24 | 31 | 33 | 35 | 37 | 50 | 51 | 54 | 55 | 61 | 62 | 65 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 02 | 07 | 09 | 13 | 23 | 24 | 31 | 33 | 35 | 37 | 42 | 50 | 51 | 54 | 61 | 62 | 72 | 73 | 78 | 80 |
| **NPTS_s20** | 02 | 03 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 52 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 09, 13, 50, 73
- **≥5/6 models**: (5 numbers) 02, 09, 13, 50, 73
- **≥4/6 models**: (16 numbers) 02, 07, 09, 13, 24, 31, 33, 35, 37, 50, 51, 54, 62, 73, 78, 80
- **≥3/6 models**: (22 numbers) 02, 07, 09, 13, 23, 24, 31, 33, 34, 35, 37, 42, 50, 51, 54, 61, 62, 72, 73, 77, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 50 | 6/6 ██████ |
| 13 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 02 | 5/6 █████ |
| 80 | 4/6 ████ |
| 31 | 4/6 ████ |
| 07 | 4/6 ████ |
| 78 | 4/6 ████ |
| 35 | 4/6 ████ |
| 54 | 4/6 ████ |
| 24 | 4/6 ████ |
| 62 | 4/6 ████ |
| 51 | 4/6 ████ |
| 37 | 4/6 ████ |
| 33 | 4/6 ████ |
| 42 | 3/6 ███ |
| 34 | 3/6 ███ |
| 77 | 3/6 ███ |
| 23 | 3/6 ███ |
| 72 | 3/6 ███ |
| 61 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 64 | 2/6 ██ |
| 56 | 2/6 ██ |
| 32 | 2/6 ██ |
| 21 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
