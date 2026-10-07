# KL8 Sparse Statistical Predictions — 2026-10-08

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2087 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 04 | 07 | 08 | 09 | 13 | 31 | 35 | 36 | 45 | 50 | 51 | 54 | 56 | 66 | 72 | 73 | 77 | 78 | 80 |
| **Theta_s20** | 02 | 04 | 07 | 08 | 09 | 13 | 31 | 35 | 50 | 51 | 54 | 56 | 62 | 65 | 66 | 72 | 73 | 77 | 78 | 80 |
| **Theta_s40** | 02 | 04 | 07 | 08 | 09 | 31 | 35 | 36 | 50 | 51 | 54 | 56 | 61 | 62 | 65 | 66 | 72 | 73 | 78 | 80 |
| **ETS_s20** | 02 | 04 | 07 | 08 | 09 | 13 | 31 | 35 | 50 | 51 | 54 | 56 | 62 | 65 | 66 | 72 | 73 | 77 | 78 | 80 |
| **NPTS_s20** | 02 | 09 | 12 | 13 | 21 | 27 | 28 | 32 | 33 | 34 | 41 | 50 | 52 | 56 | 58 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 09 | 12 | 13 | 15 | 21 | 27 | 28 | 32 | 34 | 41 | 50 | 52 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 02, 09, 50, 56, 73
- **≥5/6 models**: (7 numbers) 02, 09, 13, 50, 56, 73, 77
- **≥4/6 models**: (18 numbers) 02, 04, 07, 08, 09, 13, 31, 35, 50, 51, 54, 56, 66, 72, 73, 77, 78, 80
- **≥3/6 models**: (20 numbers) 02, 04, 07, 08, 09, 13, 31, 35, 50, 51, 54, 56, 62, 65, 66, 72, 73, 77, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 56 | 6/6 ██████ |
| 50 | 6/6 ██████ |
| 77 | 5/6 █████ |
| 13 | 5/6 █████ |
| 54 | 4/6 ████ |
| 51 | 4/6 ████ |
| 72 | 4/6 ████ |
| 80 | 4/6 ████ |
| 66 | 4/6 ████ |
| 31 | 4/6 ████ |
| 07 | 4/6 ████ |
| 78 | 4/6 ████ |
| 08 | 4/6 ████ |
| 35 | 4/6 ████ |
| 04 | 4/6 ████ |
| 62 | 3/6 ███ |
| 65 | 3/6 ███ |
| 36 | 2/6 ██ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 27 | 2/6 ██ |
| 64 | 2/6 ██ |
| 32 | 2/6 ██ |
| 69 | 2/6 ██ |
| 21 | 2/6 ██ |
| 28 | 2/6 ██ |
| 52 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
