# KL8 Sparse Statistical Predictions — 2026-10-09

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2088 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 09 | 16 | 20 | 26 | 35 | 42 | 45 | 50 | 51 | 54 | 56 | 59 | 60 | 61 | 72 | 73 | 77 | 79 | 80 |
| **Theta_s20** | 02 | 09 | 20 | 31 | 35 | 42 | 45 | 50 | 51 | 54 | 56 | 59 | 60 | 61 | 66 | 72 | 73 | 78 | 79 | 80 |
| **Theta_s40** | 02 | 04 | 08 | 09 | 20 | 31 | 35 | 42 | 44 | 50 | 51 | 54 | 61 | 62 | 65 | 66 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 02 | 09 | 20 | 31 | 35 | 42 | 45 | 50 | 51 | 54 | 56 | 59 | 60 | 61 | 66 | 72 | 73 | 78 | 79 | 80 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 56 | 58 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 09, 50, 73
- **≥5/6 models**: (5 numbers) 02, 09, 50, 56, 73
- **≥4/6 models**: (13 numbers) 02, 09, 20, 35, 42, 50, 51, 54, 56, 61, 72, 73, 80
- **≥3/6 models**: (22 numbers) 02, 08, 09, 20, 31, 35, 42, 45, 50, 51, 54, 56, 59, 60, 61, 66, 72, 73, 77, 78, 79, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 50 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 56 | 5/6 █████ |
| 54 | 4/6 ████ |
| 35 | 4/6 ████ |
| 42 | 4/6 ████ |
| 20 | 4/6 ████ |
| 51 | 4/6 ████ |
| 61 | 4/6 ████ |
| 72 | 4/6 ████ |
| 80 | 4/6 ████ |
| 45 | 3/6 ███ |
| 79 | 3/6 ███ |
| 59 | 3/6 ███ |
| 77 | 3/6 ███ |
| 60 | 3/6 ███ |
| 31 | 3/6 ███ |
| 66 | 3/6 ███ |
| 78 | 3/6 ███ |
| 08 | 3/6 ███ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 71 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 21 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
