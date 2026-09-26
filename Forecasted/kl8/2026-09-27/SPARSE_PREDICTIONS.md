# KL8 Sparse Statistical Predictions — 2026-09-27

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2080 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 08 | 13 | 24 | 26 | 29 | 30 | 31 | 36 | 44 | 50 | 54 | 61 | 62 | 66 | 73 | 74 | 76 | 79 |
| **Theta_s20** | 02 | 04 | 08 | 13 | 23 | 24 | 26 | 29 | 31 | 44 | 50 | 51 | 54 | 61 | 62 | 65 | 66 | 73 | 74 | 76 |
| **Theta_s40** | 02 | 04 | 08 | 29 | 31 | 36 | 44 | 47 | 50 | 51 | 53 | 54 | 61 | 62 | 65 | 66 | 73 | 74 | 76 | 78 |
| **ETS_s20** | 02 | 04 | 08 | 13 | 23 | 24 | 26 | 29 | 31 | 44 | 50 | 51 | 54 | 61 | 62 | 65 | 66 | 73 | 74 | 76 |
| **NPTS_s20** | 02 | 08 | 09 | 11 | 12 | 20 | 21 | 27 | 32 | 41 | 46 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 08 | 09 | 12 | 21 | 27 | 28 | 32 | 34 | 41 | 46 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 08, 50, 73
- **≥5/6 models**: (4 numbers) 02, 08, 50, 73
- **≥4/6 models**: (14 numbers) 02, 04, 08, 29, 31, 44, 50, 54, 61, 62, 66, 73, 74, 76
- **≥3/6 models**: (19 numbers) 02, 04, 08, 13, 24, 26, 29, 31, 44, 50, 51, 54, 61, 62, 65, 66, 73, 74, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 50 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 08 | 6/6 ██████ |
| 54 | 4/6 ████ |
| 74 | 4/6 ████ |
| 76 | 4/6 ████ |
| 44 | 4/6 ████ |
| 62 | 4/6 ████ |
| 66 | 4/6 ████ |
| 61 | 4/6 ████ |
| 31 | 4/6 ████ |
| 04 | 4/6 ████ |
| 29 | 4/6 ████ |
| 13 | 3/6 ███ |
| 24 | 3/6 ███ |
| 26 | 3/6 ███ |
| 65 | 3/6 ███ |
| 51 | 3/6 ███ |
| 36 | 2/6 ██ |
| 23 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 41 | 2/6 ██ |
| 77 | 2/6 ██ |
| 69 | 2/6 ██ |
| 56 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 71 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
