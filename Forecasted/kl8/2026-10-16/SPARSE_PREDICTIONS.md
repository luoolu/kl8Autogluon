# KL8 Sparse Statistical Predictions — 2026-10-16

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2095 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 09 | 27 | 31 | 35 | 38 | 40 | 41 | 43 | 44 | 45 | 47 | 48 | 51 | 52 | 54 | 56 | 63 | 64 | 76 |
| **Theta_s20** | 07 | 08 | 09 | 20 | 27 | 31 | 35 | 40 | 41 | 43 | 44 | 45 | 48 | 51 | 52 | 54 | 56 | 63 | 73 | 76 |
| **Theta_s40** | 02 | 07 | 08 | 09 | 20 | 31 | 35 | 44 | 45 | 50 | 51 | 52 | 54 | 56 | 59 | 62 | 63 | 65 | 73 | 76 |
| **ETS_s20** | 07 | 08 | 09 | 20 | 27 | 31 | 35 | 40 | 41 | 43 | 44 | 45 | 48 | 51 | 52 | 54 | 56 | 63 | 73 | 76 |
| **NPTS_s20** | 02 | 09 | 12 | 13 | 14 | 20 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 58 | 64 | 69 | 71 | 77 | 80 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 14 | 21 | 26 | 27 | 32 | 34 | 41 | 46 | 50 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (1 numbers) 09
- **≥5/6 models**: (4 numbers) 09, 27, 41, 56
- **≥4/6 models**: (16 numbers) 08, 09, 20, 27, 31, 35, 41, 44, 45, 51, 52, 54, 56, 63, 73, 76
- **≥3/6 models**: (23 numbers) 02, 07, 08, 09, 20, 27, 31, 35, 40, 41, 43, 44, 45, 48, 50, 51, 52, 54, 56, 63, 64, 73, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 6/6 ██████ |
| 27 | 5/6 █████ |
| 56 | 5/6 █████ |
| 41 | 5/6 █████ |
| 35 | 4/6 ████ |
| 54 | 4/6 ████ |
| 63 | 4/6 ████ |
| 44 | 4/6 ████ |
| 45 | 4/6 ████ |
| 76 | 4/6 ████ |
| 31 | 4/6 ████ |
| 51 | 4/6 ████ |
| 52 | 4/6 ████ |
| 08 | 4/6 ████ |
| 73 | 4/6 ████ |
| 20 | 4/6 ████ |
| 43 | 3/6 ███ |
| 48 | 3/6 ███ |
| 64 | 3/6 ███ |
| 40 | 3/6 ███ |
| 07 | 3/6 ███ |
| 50 | 3/6 ███ |
| 02 | 3/6 ███ |
| 26 | 2/6 ██ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 34 | 2/6 ██ |
| 58 | 2/6 ██ |
| 46 | 2/6 ██ |
| 13 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
