# KL8 Sparse Statistical Predictions — 2026-10-31

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2110 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 07 | 09 | 11 | 16 | 17 | 22 | 27 | 34 | 47 | 50 | 56 | 58 | 61 | 66 | 68 | 73 | 75 | 78 |
| **Theta_s20** | 05 | 07 | 09 | 11 | 16 | 17 | 22 | 27 | 34 | 41 | 47 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **Theta_s40** | 05 | 07 | 09 | 11 | 16 | 17 | 22 | 27 | 41 | 44 | 47 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **ETS_s20** | 05 | 07 | 09 | 11 | 16 | 17 | 22 | 27 | 34 | 41 | 47 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 12 | 16 | 21 | 25 | 26 | 27 | 41 | 46 | 52 | 53 | 57 | 58 | 66 | 69 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 32 | 41 | 46 | 53 | 56 | 57 | 58 | 66 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 27, 58, 66, 73
- **≥5/6 models**: (9 numbers) 07, 09, 16, 27, 41, 56, 58, 66, 73
- **≥4/6 models**: (18 numbers) 05, 07, 09, 11, 16, 17, 22, 27, 41, 47, 56, 58, 61, 66, 68, 73, 75, 78
- **≥3/6 models**: (21 numbers) 02, 05, 07, 09, 11, 16, 17, 22, 27, 34, 41, 47, 56, 58, 61, 66, 68, 72, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 58 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 66 | 6/6 ██████ |
| 56 | 5/6 █████ |
| 09 | 5/6 █████ |
| 16 | 5/6 █████ |
| 07 | 5/6 █████ |
| 41 | 5/6 █████ |
| 05 | 4/6 ████ |
| 47 | 4/6 ████ |
| 75 | 4/6 ████ |
| 68 | 4/6 ████ |
| 78 | 4/6 ████ |
| 22 | 4/6 ████ |
| 61 | 4/6 ████ |
| 17 | 4/6 ████ |
| 11 | 4/6 ████ |
| 34 | 3/6 ███ |
| 02 | 3/6 ███ |
| 72 | 3/6 ███ |
| 12 | 2/6 ██ |
| 57 | 2/6 ██ |
| 53 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 08 | 2/6 ██ |
| 21 | 2/6 ██ |
| 71 | 2/6 ██ |
| 69 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
