# KL8 Sparse Statistical Predictions — 2026-10-26

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2105 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 07 | 08 | 09 | 11 | 16 | 22 | 34 | 36 | 41 | 43 | 44 | 52 | 53 | 58 | 61 | 70 | 71 | 72 | 80 |
| **Theta_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 16 | 22 | 34 | 39 | 41 | 43 | 44 | 52 | 60 | 61 | 66 | 70 | 72 | 80 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 15 | 30 | 31 | 35 | 41 | 43 | 44 | 52 | 60 | 61 | 66 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 16 | 22 | 34 | 39 | 41 | 43 | 44 | 52 | 60 | 61 | 66 | 70 | 72 | 80 |
| **NPTS_s20** | 02 | 12 | 13 | 21 | 25 | 26 | 27 | 29 | 35 | 41 | 46 | 51 | 53 | 56 | 59 | 64 | 66 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 35 | 41 | 46 | 50 | 53 | 56 | 58 | 59 | 64 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 41
- **≥5/6 models**: (3 numbers) 08, 09, 41
- **≥4/6 models**: (13 numbers) 01, 07, 08, 09, 11, 41, 43, 44, 52, 61, 66, 72, 80
- **≥3/6 models**: (23 numbers) 01, 07, 08, 09, 11, 15, 16, 22, 34, 35, 41, 43, 44, 52, 53, 60, 61, 66, 70, 71, 72, 73, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 09 | 5/6 █████ |
| 08 | 5/6 █████ |
| 11 | 4/6 ████ |
| 07 | 4/6 ████ |
| 43 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 44 | 4/6 ████ |
| 52 | 4/6 ████ |
| 80 | 4/6 ████ |
| 61 | 4/6 ████ |
| 66 | 4/6 ████ |
| 34 | 3/6 ███ |
| 53 | 3/6 ███ |
| 16 | 3/6 ███ |
| 22 | 3/6 ███ |
| 71 | 3/6 ███ |
| 70 | 3/6 ███ |
| 15 | 3/6 ███ |
| 60 | 3/6 ███ |
| 73 | 3/6 ███ |
| 35 | 3/6 ███ |
| 58 | 2/6 ██ |
| 39 | 2/6 ██ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
