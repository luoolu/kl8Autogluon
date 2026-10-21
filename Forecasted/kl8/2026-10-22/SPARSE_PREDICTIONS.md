# KL8 Sparse Statistical Predictions — 2026-10-22

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2101 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 07 | 08 | 09 | 11 | 15 | 17 | 23 | 27 | 30 | 38 | 39 | 43 | 48 | 49 | 60 | 66 | 70 | 71 | 72 |
| **Theta_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 17 | 27 | 30 | 31 | 38 | 39 | 43 | 44 | 48 | 60 | 66 | 70 | 72 | 73 |
| **Theta_s40** | 01 | 07 | 08 | 09 | 11 | 15 | 17 | 27 | 30 | 31 | 35 | 44 | 48 | 51 | 54 | 60 | 65 | 66 | 72 | 73 |
| **ETS_s20** | 01 | 07 | 08 | 09 | 11 | 15 | 17 | 27 | 30 | 31 | 38 | 39 | 43 | 44 | 48 | 60 | 66 | 70 | 72 | 73 |
| **NPTS_s20** | 02 | 03 | 08 | 09 | 12 | 13 | 18 | 21 | 26 | 27 | 32 | 41 | 46 | 53 | 57 | 58 | 59 | 66 | 71 | 77 |
| **NPTS_s40** | 02 | 03 | 08 | 09 | 12 | 13 | 21 | 26 | 27 | 28 | 32 | 34 | 41 | 46 | 53 | 56 | 58 | 69 | 71 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 08, 09, 27
- **≥5/6 models**: (4 numbers) 08, 09, 27, 66
- **≥4/6 models**: (13 numbers) 01, 07, 08, 09, 11, 15, 17, 27, 30, 48, 60, 66, 72
- **≥3/6 models**: (21 numbers) 01, 07, 08, 09, 11, 15, 17, 27, 30, 31, 38, 39, 43, 44, 48, 60, 66, 70, 71, 72, 73


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 08 | 6/6 ██████ |
| 66 | 5/6 █████ |
| 30 | 4/6 ████ |
| 17 | 4/6 ████ |
| 11 | 4/6 ████ |
| 15 | 4/6 ████ |
| 72 | 4/6 ████ |
| 01 | 4/6 ████ |
| 48 | 4/6 ████ |
| 60 | 4/6 ████ |
| 07 | 4/6 ████ |
| 70 | 3/6 ███ |
| 43 | 3/6 ███ |
| 38 | 3/6 ███ |
| 39 | 3/6 ███ |
| 71 | 3/6 ███ |
| 31 | 3/6 ███ |
| 44 | 3/6 ███ |
| 73 | 3/6 ███ |
| 02 | 2/6 ██ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 41 | 2/6 ██ |
| 46 | 2/6 ██ |
| 21 | 2/6 ██ |
| 58 | 2/6 ██ |
| 32 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
