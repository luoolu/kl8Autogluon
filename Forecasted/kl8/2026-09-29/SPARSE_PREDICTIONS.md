# KL8 Sparse Statistical Predictions — 2026-09-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2082 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 07 | 13 | 17 | 21 | 23 | 30 | 31 | 35 | 42 | 50 | 54 | 61 | 72 | 73 | 74 | 78 | 79 | 80 |
| **Theta_s20** | 01 | 02 | 13 | 21 | 23 | 28 | 31 | 35 | 50 | 53 | 54 | 61 | 62 | 66 | 72 | 73 | 74 | 76 | 78 | 79 |
| **Theta_s40** | 02 | 08 | 21 | 23 | 28 | 31 | 35 | 44 | 50 | 51 | 53 | 55 | 61 | 62 | 65 | 72 | 73 | 74 | 76 | 78 |
| **ETS_s20** | 01 | 02 | 13 | 21 | 23 | 28 | 31 | 35 | 50 | 53 | 54 | 61 | 62 | 66 | 72 | 73 | 74 | 76 | 78 | 79 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 20 | 21 | 27 | 32 | 34 | 41 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 | 80 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 21, 73
- **≥5/6 models**: (5 numbers) 02, 13, 21, 50, 73
- **≥4/6 models**: (13 numbers) 02, 13, 21, 23, 28, 31, 35, 50, 61, 72, 73, 74, 78
- **≥3/6 models**: (20 numbers) 01, 02, 08, 13, 21, 23, 28, 31, 35, 50, 53, 54, 61, 62, 72, 73, 74, 76, 78, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 50 | 5/6 █████ |
| 13 | 5/6 █████ |
| 35 | 4/6 ████ |
| 72 | 4/6 ████ |
| 61 | 4/6 ████ |
| 23 | 4/6 ████ |
| 78 | 4/6 ████ |
| 31 | 4/6 ████ |
| 74 | 4/6 ████ |
| 28 | 4/6 ████ |
| 79 | 3/6 ███ |
| 01 | 3/6 ███ |
| 54 | 3/6 ███ |
| 76 | 3/6 ███ |
| 62 | 3/6 ███ |
| 53 | 3/6 ███ |
| 08 | 3/6 ███ |
| 80 | 2/6 ██ |
| 66 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 56 | 2/6 ██ |
| 77 | 2/6 ██ |
| 71 | 2/6 ██ |
| 64 | 2/6 ██ |
| 69 | 2/6 ██ |
| 41 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
