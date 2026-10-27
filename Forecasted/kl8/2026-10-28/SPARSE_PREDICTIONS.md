# KL8 Sparse Statistical Predictions — 2026-10-28

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2107 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 05 | 09 | 22 | 27 | 30 | 37 | 41 | 44 | 47 | 52 | 56 | 58 | 61 | 69 | 72 | 75 | 78 | 80 |
| **Theta_s20** | 01 | 03 | 07 | 09 | 11 | 22 | 27 | 30 | 37 | 41 | 43 | 44 | 52 | 56 | 58 | 61 | 72 | 75 | 78 | 80 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 22 | 27 | 30 | 31 | 37 | 41 | 43 | 44 | 52 | 56 | 61 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 01 | 03 | 07 | 09 | 11 | 22 | 27 | 30 | 37 | 41 | 43 | 44 | 52 | 56 | 58 | 61 | 72 | 75 | 78 | 80 |
| **NPTS_s20** | 02 | 08 | 12 | 14 | 21 | 26 | 27 | 29 | 35 | 41 | 46 | 53 | 56 | 57 | 59 | 64 | 66 | 69 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 12 | 13 | 14 | 21 | 26 | 27 | 35 | 41 | 46 | 53 | 56 | 57 | 59 | 64 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 27, 41, 56
- **≥5/6 models**: (3 numbers) 27, 41, 56
- **≥4/6 models**: (14 numbers) 01, 09, 22, 27, 30, 37, 41, 44, 52, 56, 61, 72, 78, 80
- **≥3/6 models**: (23 numbers) 01, 03, 07, 08, 09, 11, 22, 27, 30, 37, 41, 43, 44, 52, 56, 58, 61, 69, 72, 73, 75, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 09 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 22 | 4/6 ████ |
| 52 | 4/6 ████ |
| 80 | 4/6 ████ |
| 44 | 4/6 ████ |
| 37 | 4/6 ████ |
| 61 | 4/6 ████ |
| 78 | 4/6 ████ |
| 30 | 4/6 ████ |
| 03 | 3/6 ███ |
| 58 | 3/6 ███ |
| 69 | 3/6 ███ |
| 75 | 3/6 ███ |
| 11 | 3/6 ███ |
| 43 | 3/6 ███ |
| 07 | 3/6 ███ |
| 08 | 3/6 ███ |
| 73 | 3/6 ███ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 21 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
