# KL8 Sparse Statistical Predictions — 2026-11-09

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2119 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 07 | 12 | 13 | 16 | 25 | 29 | 36 | 42 | 43 | 44 | 45 | 48 | 49 | 50 | 57 | 58 | 72 | 75 |
| **Theta_s20** | 02 | 05 | 07 | 11 | 16 | 19 | 25 | 27 | 34 | 36 | 42 | 43 | 44 | 45 | 50 | 56 | 58 | 72 | 73 | 75 |
| **Theta_s40** | 02 | 05 | 07 | 09 | 11 | 16 | 25 | 27 | 36 | 42 | 43 | 44 | 45 | 50 | 56 | 58 | 66 | 72 | 73 | 75 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 41 | 44 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 51 | 52 | 53 | 54 | 59 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (2 numbers) 02, 07
- **≥4/5 models**: (7 numbers) 02, 07, 11, 27, 44, 50, 73
- **≥3/5 models**: (18 numbers) 02, 05, 07, 11, 12, 16, 25, 27, 36, 42, 43, 44, 45, 50, 58, 72, 73, 75
- **≥2/5 models**: (30 numbers) 02, 05, 07, 08, 09, 11, 12, 15, 16, 21, 25, 27, 35, 36, 42, 43, 44, 45, 50, 51, 53, 54, 56, 58, 63, 71, 72, 73, 75, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 5/5 █████ |
| 07 | 5/5 █████ |
| 50 | 4/5 ████ |
| 44 | 4/5 ████ |
| 73 | 4/5 ████ |
| 11 | 4/5 ████ |
| 27 | 4/5 ████ |
| 25 | 3/5 ███ |
| 43 | 3/5 ███ |
| 05 | 3/5 ███ |
| 42 | 3/5 ███ |
| 58 | 3/5 ███ |
| 36 | 3/5 ███ |
| 45 | 3/5 ███ |
| 72 | 3/5 ███ |
| 75 | 3/5 ███ |
| 16 | 3/5 ███ |
| 12 | 3/5 ███ |
| 56 | 2/5 ██ |
| 09 | 2/5 ██ |
| 53 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |
| 08 | 2/5 ██ |
| 15 | 2/5 ██ |
| 63 | 2/5 ██ |
| 21 | 2/5 ██ |
| 35 | 2/5 ██ |
| 51 | 2/5 ██ |
| 80 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
