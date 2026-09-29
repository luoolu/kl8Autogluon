# KL8 Sparse Statistical Predictions — 2026-09-30

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2083 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 04 | 06 | 15 | 17 | 23 | 33 | 35 | 42 | 44 | 50 | 54 | 55 | 61 | 65 | 72 | 73 | 78 | 79 | 80 |
| **Theta_s20** | 01 | 02 | 04 | 17 | 23 | 31 | 33 | 35 | 42 | 44 | 50 | 54 | 55 | 61 | 65 | 72 | 73 | 76 | 78 | 80 |
| **Theta_s40** | 02 | 04 | 17 | 28 | 31 | 33 | 35 | 44 | 50 | 51 | 53 | 54 | 55 | 61 | 62 | 65 | 72 | 73 | 76 | 78 |
| **ETS_s20** | 01 | 02 | 04 | 17 | 23 | 31 | 33 | 35 | 42 | 44 | 50 | 54 | 55 | 61 | 65 | 72 | 73 | 76 | 78 | 80 |
| **NPTS_s20** | 02 | 08 | 12 | 13 | 20 | 21 | 27 | 28 | 32 | 34 | 41 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 74 | 77 |
| **NPTS_s40** | 02 | 12 | 13 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 74 | 77 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 73
- **≥5/6 models**: (3 numbers) 02, 50, 73
- **≥4/6 models**: (14 numbers) 02, 04, 17, 33, 35, 44, 50, 54, 55, 61, 65, 72, 73, 78
- **≥3/6 models**: (21 numbers) 01, 02, 04, 17, 23, 28, 31, 33, 35, 42, 44, 50, 54, 55, 61, 65, 72, 73, 76, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 50 | 5/6 █████ |
| 02 | 5/6 █████ |
| 72 | 4/6 ████ |
| 61 | 4/6 ████ |
| 78 | 4/6 ████ |
| 54 | 4/6 ████ |
| 17 | 4/6 ████ |
| 35 | 4/6 ████ |
| 33 | 4/6 ████ |
| 44 | 4/6 ████ |
| 55 | 4/6 ████ |
| 04 | 4/6 ████ |
| 65 | 4/6 ████ |
| 80 | 3/6 ███ |
| 42 | 3/6 ███ |
| 01 | 3/6 ███ |
| 23 | 3/6 ███ |
| 31 | 3/6 ███ |
| 76 | 3/6 ███ |
| 28 | 3/6 ███ |
| 15 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 56 | 2/6 ██ |
| 77 | 2/6 ██ |
| 71 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
