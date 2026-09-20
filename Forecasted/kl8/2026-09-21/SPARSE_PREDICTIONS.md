# KL8 Sparse Statistical Predictions — 2026-09-21

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2074 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 02 | 04 | 08 | 23 | 29 | 31 | 41 | 46 | 49 | 50 | 51 | 52 | 53 | 54 | 59 | 62 | 65 | 72 | 74 |
| **Theta_s20** | 04 | 08 | 09 | 23 | 28 | 29 | 31 | 41 | 50 | 51 | 52 | 53 | 54 | 59 | 62 | 63 | 65 | 68 | 72 | 76 |
| **Theta_s40** | 03 | 04 | 08 | 09 | 28 | 29 | 31 | 41 | 47 | 50 | 51 | 52 | 53 | 55 | 62 | 63 | 65 | 68 | 76 | 78 |
| **ETS_s20** | 04 | 08 | 09 | 23 | 28 | 29 | 31 | 41 | 50 | 51 | 52 | 53 | 54 | 59 | 62 | 63 | 65 | 68 | 72 | 76 |
| **NPTS_s20** | 02 | 04 | 08 | 12 | 13 | 15 | 21 | 27 | 34 | 41 | 46 | 52 | 56 | 58 | 59 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 12 | 13 | 15 | 21 | 27 | 32 | 34 | 35 | 41 | 46 | 52 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (2 numbers) 41, 52
- **≥5/6 models**: (4 numbers) 04, 08, 41, 52
- **≥4/6 models**: (13 numbers) 04, 08, 29, 31, 41, 50, 51, 52, 53, 59, 62, 63, 65
- **≥3/6 models**: (22 numbers) 02, 04, 08, 09, 23, 28, 29, 31, 41, 46, 50, 51, 52, 53, 54, 59, 62, 63, 65, 68, 72, 76


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 41 | 6/6 ██████ |
| 52 | 6/6 ██████ |
| 08 | 5/6 █████ |
| 04 | 5/6 █████ |
| 65 | 4/6 ████ |
| 62 | 4/6 ████ |
| 51 | 4/6 ████ |
| 53 | 4/6 ████ |
| 29 | 4/6 ████ |
| 31 | 4/6 ████ |
| 59 | 4/6 ████ |
| 50 | 4/6 ████ |
| 63 | 4/6 ████ |
| 72 | 3/6 ███ |
| 54 | 3/6 ███ |
| 23 | 3/6 ███ |
| 46 | 3/6 ███ |
| 02 | 3/6 ███ |
| 68 | 3/6 ███ |
| 09 | 3/6 ███ |
| 76 | 3/6 ███ |
| 28 | 3/6 ███ |
| 27 | 2/6 ██ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 56 | 2/6 ██ |
| 73 | 2/6 ██ |
| 21 | 2/6 ██ |
| 69 | 2/6 ██ |
| 77 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
