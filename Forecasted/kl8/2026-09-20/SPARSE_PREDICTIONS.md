# KL8 Sparse Statistical Predictions — 2026-09-20

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2073 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 03 | 04 | 08 | 09 | 10 | 28 | 29 | 31 | 41 | 49 | 50 | 51 | 52 | 53 | 62 | 63 | 65 | 66 | 68 | 76 |
| **Theta_s20** | 03 | 04 | 08 | 09 | 28 | 29 | 31 | 41 | 50 | 51 | 52 | 53 | 55 | 62 | 63 | 65 | 66 | 68 | 76 | 78 |
| **Theta_s40** | 03 | 04 | 08 | 09 | 28 | 29 | 35 | 36 | 41 | 50 | 51 | 52 | 53 | 55 | 62 | 63 | 65 | 68 | 76 | 78 |
| **ETS_s20** | 03 | 04 | 08 | 09 | 28 | 29 | 31 | 41 | 50 | 51 | 52 | 53 | 55 | 62 | 63 | 65 | 66 | 68 | 76 | 78 |
| **NPTS_s20** | 02 | 04 | 05 | 08 | 09 | 12 | 13 | 21 | 27 | 34 | 35 | 41 | 46 | 52 | 56 | 64 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 05 | 09 | 12 | 13 | 15 | 21 | 27 | 34 | 35 | 41 | 46 | 52 | 56 | 63 | 64 | 69 | 71 | 73 | 77 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 09, 41, 52
- **≥5/6 models**: (6 numbers) 04, 08, 09, 41, 52, 63
- **≥4/6 models**: (16 numbers) 03, 04, 08, 09, 28, 29, 41, 50, 51, 52, 53, 62, 63, 65, 68, 76
- **≥3/6 models**: (21 numbers) 03, 04, 08, 09, 28, 29, 31, 35, 41, 50, 51, 52, 53, 55, 62, 63, 65, 66, 68, 76, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 52 | 6/6 ██████ |
| 41 | 6/6 ██████ |
| 09 | 6/6 ██████ |
| 08 | 5/6 █████ |
| 04 | 5/6 █████ |
| 63 | 5/6 █████ |
| 53 | 4/6 ████ |
| 65 | 4/6 ████ |
| 62 | 4/6 ████ |
| 51 | 4/6 ████ |
| 50 | 4/6 ████ |
| 29 | 4/6 ████ |
| 76 | 4/6 ████ |
| 68 | 4/6 ████ |
| 03 | 4/6 ████ |
| 28 | 4/6 ████ |
| 66 | 3/6 ███ |
| 31 | 3/6 ███ |
| 55 | 3/6 ███ |
| 78 | 3/6 ███ |
| 35 | 3/6 ███ |
| 12 | 2/6 ██ |
| 27 | 2/6 ██ |
| 02 | 2/6 ██ |
| 71 | 2/6 ██ |
| 73 | 2/6 ██ |
| 69 | 2/6 ██ |
| 56 | 2/6 ██ |
| 21 | 2/6 ██ |
| 34 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
