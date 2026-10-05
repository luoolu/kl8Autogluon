# KL8 Sparse Statistical Predictions — 2026-10-06

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2085 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 07 | 13 | 15 | 21 | 24 | 30 | 31 | 33 | 37 | 42 | 50 | 54 | 60 | 61 | 62 | 66 | 72 | 73 | 79 | 80 |
| **Theta_s20** | 09 | 13 | 15 | 21 | 24 | 31 | 33 | 35 | 37 | 42 | 50 | 54 | 61 | 62 | 66 | 72 | 73 | 78 | 79 | 80 |
| **Theta_s40** | 15 | 21 | 24 | 31 | 33 | 35 | 37 | 42 | 50 | 51 | 54 | 55 | 61 | 62 | 65 | 66 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 09 | 13 | 15 | 21 | 24 | 31 | 33 | 35 | 37 | 42 | 50 | 54 | 61 | 62 | 66 | 72 | 73 | 78 | 79 | 80 |
| **NPTS_s20** | 02 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 33 | 34 | 41 | 52 | 56 | 59 | 64 | 69 | 71 | 73 | 74 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 52 | 56 | 59 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 21, 73
- **≥5/6 models**: (5 numbers) 13, 21, 33, 50, 73
- **≥4/6 models**: (17 numbers) 09, 13, 15, 21, 24, 31, 33, 37, 42, 50, 54, 61, 62, 66, 72, 73, 80
- **≥3/6 models**: (20 numbers) 09, 13, 15, 21, 24, 31, 33, 35, 37, 42, 50, 54, 61, 62, 66, 72, 73, 78, 79, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 21 | 6/6 ██████ |
| 33 | 5/6 █████ |
| 50 | 5/6 █████ |
| 13 | 5/6 █████ |
| 80 | 4/6 ████ |
| 42 | 4/6 ████ |
| 54 | 4/6 ████ |
| 24 | 4/6 ████ |
| 62 | 4/6 ████ |
| 37 | 4/6 ████ |
| 15 | 4/6 ████ |
| 72 | 4/6 ████ |
| 61 | 4/6 ████ |
| 31 | 4/6 ████ |
| 66 | 4/6 ████ |
| 09 | 4/6 ████ |
| 79 | 3/6 ███ |
| 78 | 3/6 ███ |
| 35 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 56 | 2/6 ██ |
| 64 | 2/6 ██ |
| 69 | 2/6 ██ |
| 41 | 2/6 ██ |
| 77 | 2/6 ██ |
| 28 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
