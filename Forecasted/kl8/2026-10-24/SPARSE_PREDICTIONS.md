# KL8 Sparse Statistical Predictions — 2026-10-24

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2103 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 08 | 09 | 11 | 13 | 17 | 23 | 27 | 30 | 32 | 40 | 41 | 43 | 44 | 53 | 66 | 70 | 71 | 72 | 80 |
| **Theta_s20** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 35 | 40 | 43 | 44 | 48 | 52 | 63 | 66 | 70 | 72 | 73 |
| **Theta_s40** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 31 | 35 | 43 | 44 | 48 | 51 | 55 | 63 | 66 | 72 | 73 |
| **ETS_s20** | 01 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 35 | 40 | 43 | 44 | 48 | 52 | 63 | 66 | 70 | 72 | 73 |
| **NPTS_s20** | 02 | 08 | 09 | 12 | 13 | 21 | 25 | 26 | 27 | 32 | 35 | 41 | 46 | 51 | 53 | 57 | 58 | 66 | 71 | 74 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 53 | 56 | 58 | 64 | 66 | 71 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 08, 09, 27, 66
- **≥5/6 models**: (4 numbers) 08, 09, 27, 66
- **≥4/6 models**: (13 numbers) 01, 08, 09, 11, 17, 23, 27, 30, 35, 43, 44, 66, 72
- **≥3/6 models**: (24 numbers) 01, 08, 09, 11, 13, 15, 17, 23, 27, 30, 32, 35, 40, 41, 43, 44, 48, 53, 63, 66, 70, 71, 72, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 08 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 66 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 43 | 4/6 ████ |
| 11 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 23 | 4/6 ████ |
| 30 | 4/6 ████ |
| 44 | 4/6 ████ |
| 17 | 4/6 ████ |
| 35 | 4/6 ████ |
| 71 | 3/6 ███ |
| 13 | 3/6 ███ |
| 32 | 3/6 ███ |
| 40 | 3/6 ███ |
| 70 | 3/6 ███ |
| 53 | 3/6 ███ |
| 41 | 3/6 ███ |
| 73 | 3/6 ███ |
| 63 | 3/6 ███ |
| 48 | 3/6 ███ |
| 15 | 3/6 ███ |
| 52 | 2/6 ██ |
| 51 | 2/6 ██ |
| 02 | 2/6 ██ |
| 12 | 2/6 ██ |
| 26 | 2/6 ██ |
| 46 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
