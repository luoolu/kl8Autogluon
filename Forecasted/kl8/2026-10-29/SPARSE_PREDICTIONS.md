# KL8 Sparse Statistical Predictions — 2026-10-29

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2108 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 05 | 09 | 16 | 22 | 25 | 27 | 41 | 44 | 52 | 55 | 56 | 58 | 68 | 69 | 70 | 72 | 75 | 80 |
| **Theta_s20** | 01 | 09 | 11 | 16 | 22 | 25 | 27 | 41 | 44 | 52 | 55 | 56 | 58 | 61 | 66 | 68 | 70 | 72 | 75 | 80 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 27 | 37 | 41 | 44 | 52 | 55 | 56 | 58 | 61 | 66 | 68 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 01 | 09 | 11 | 16 | 22 | 25 | 27 | 41 | 44 | 52 | 55 | 56 | 58 | 61 | 66 | 68 | 70 | 72 | 75 | 80 |
| **NPTS_s20** | 02 | 07 | 08 | 12 | 14 | 21 | 26 | 27 | 29 | 35 | 41 | 46 | 51 | 53 | 57 | 66 | 69 | 71 | 73 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 35 | 41 | 46 | 53 | 56 | 57 | 59 | 69 | 71 | 73 | 74 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 27, 41
- **≥5/6 models**: (4 numbers) 09, 27, 41, 56
- **≥4/6 models**: (13 numbers) 01, 09, 27, 41, 44, 52, 55, 56, 58, 66, 68, 72, 80
- **≥3/6 models**: (23 numbers) 01, 08, 09, 11, 16, 22, 25, 27, 41, 44, 52, 55, 56, 58, 61, 66, 68, 69, 70, 72, 73, 75, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 09 | 5/6 █████ |
| 56 | 5/6 █████ |
| 58 | 4/6 ████ |
| 55 | 4/6 ████ |
| 68 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 52 | 4/6 ████ |
| 80 | 4/6 ████ |
| 44 | 4/6 ████ |
| 66 | 4/6 ████ |
| 75 | 3/6 ███ |
| 25 | 3/6 ███ |
| 16 | 3/6 ███ |
| 70 | 3/6 ███ |
| 22 | 3/6 ███ |
| 69 | 3/6 ███ |
| 11 | 3/6 ███ |
| 61 | 3/6 ███ |
| 73 | 3/6 ███ |
| 08 | 3/6 ███ |
| 07 | 2/6 ██ |
| 12 | 2/6 ██ |
| 02 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
