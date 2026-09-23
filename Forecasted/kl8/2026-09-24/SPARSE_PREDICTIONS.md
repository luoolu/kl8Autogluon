# KL8 Sparse Statistical Predictions — 2026-09-24

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2077 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 04 | 08 | 18 | 23 | 26 | 31 | 46 | 52 | 54 | 59 | 62 | 65 | 66 | 68 | 72 | 73 | 74 | 76 |
| **Theta_s20** | 02 | 04 | 08 | 09 | 18 | 26 | 29 | 31 | 50 | 51 | 52 | 53 | 62 | 65 | 66 | 68 | 72 | 73 | 74 | 76 |
| **Theta_s40** | 02 | 04 | 08 | 09 | 18 | 29 | 31 | 47 | 50 | 51 | 52 | 53 | 55 | 62 | 65 | 66 | 68 | 73 | 76 | 78 |
| **ETS_s20** | 02 | 04 | 08 | 09 | 18 | 26 | 29 | 31 | 50 | 51 | 52 | 53 | 62 | 65 | 66 | 68 | 72 | 73 | 74 | 76 |
| **NPTS_s20** | 02 | 08 | 12 | 15 | 21 | 27 | 34 | 41 | 50 | 52 | 53 | 56 | 58 | 59 | 63 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 08 | 12 | 15 | 21 | 27 | 34 | 41 | 46 | 50 | 52 | 56 | 59 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 08, 52, 73
- **≥5/6 models**: (5 numbers) 02, 08, 50, 52, 73
- **≥4/6 models**: (14 numbers) 02, 04, 08, 18, 31, 50, 52, 53, 62, 65, 66, 68, 73, 76
- **≥3/6 models**: (21 numbers) 02, 04, 08, 09, 18, 26, 29, 31, 50, 51, 52, 53, 59, 62, 65, 66, 68, 72, 73, 74, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 08 | 6/6 ██████ |
| 52 | 6/6 ██████ |
| 50 | 5/6 █████ |
| 62 | 4/6 ████ |
| 66 | 4/6 ████ |
| 31 | 4/6 ████ |
| 04 | 4/6 ████ |
| 18 | 4/6 ████ |
| 76 | 4/6 ████ |
| 68 | 4/6 ████ |
| 65 | 4/6 ████ |
| 53 | 4/6 ████ |
| 26 | 3/6 ███ |
| 74 | 3/6 ███ |
| 72 | 3/6 ███ |
| 59 | 3/6 ███ |
| 51 | 3/6 ███ |
| 29 | 3/6 ███ |
| 09 | 3/6 ███ |
| 46 | 2/6 ██ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 64 | 2/6 ██ |
| 71 | 2/6 ██ |
| 69 | 2/6 ██ |
| 21 | 2/6 ██ |
| 77 | 2/6 ██ |
| 41 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
