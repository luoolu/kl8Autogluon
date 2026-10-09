# KL8 Sparse Statistical Predictions — 2026-10-10

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2089 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 07 | 09 | 16 | 20 | 26 | 31 | 35 | 42 | 45 | 48 | 49 | 50 | 52 | 54 | 59 | 62 | 68 | 73 | 79 |
| **Theta_s20** | 02 | 07 | 09 | 16 | 26 | 31 | 35 | 42 | 45 | 49 | 50 | 51 | 52 | 54 | 59 | 61 | 62 | 72 | 73 | 79 |
| **Theta_s40** | 02 | 07 | 09 | 26 | 31 | 35 | 42 | 45 | 50 | 51 | 54 | 59 | 61 | 62 | 65 | 66 | 72 | 73 | 78 | 79 |
| **ETS_s20** | 02 | 07 | 09 | 16 | 26 | 31 | 35 | 42 | 45 | 49 | 50 | 51 | 52 | 54 | 59 | 61 | 62 | 72 | 73 | 79 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 52 | 58 | 64 | 69 | 71 | 73 | 74 | 77 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 09, 73
- **≥5/6 models**: (6 numbers) 02, 09, 26, 50, 52, 73
- **≥4/6 models**: (15 numbers) 02, 07, 09, 26, 31, 35, 42, 45, 50, 52, 54, 59, 62, 73, 79
- **≥3/6 models**: (20 numbers) 02, 07, 09, 16, 26, 31, 35, 42, 45, 49, 50, 51, 52, 54, 59, 61, 62, 72, 73, 79


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 26 | 5/6 █████ |
| 50 | 5/6 █████ |
| 52 | 5/6 █████ |
| 45 | 4/6 ████ |
| 35 | 4/6 ████ |
| 79 | 4/6 ████ |
| 59 | 4/6 ████ |
| 54 | 4/6 ████ |
| 31 | 4/6 ████ |
| 07 | 4/6 ████ |
| 62 | 4/6 ████ |
| 42 | 4/6 ████ |
| 16 | 3/6 ███ |
| 49 | 3/6 ███ |
| 51 | 3/6 ███ |
| 61 | 3/6 ███ |
| 72 | 3/6 ███ |
| 71 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 41 | 2/6 ██ |
| 64 | 2/6 ██ |
| 77 | 2/6 ██ |
| 21 | 2/6 ██ |
| 32 | 2/6 ██ |
| 69 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
