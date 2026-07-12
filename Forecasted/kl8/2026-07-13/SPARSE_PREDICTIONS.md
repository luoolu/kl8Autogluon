# KL8 Sparse Statistical Predictions — 2026-07-13

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2004 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 10 | 12 | 15 | 22 | 39 | 42 | 49 | 53 | 55 | 59 | 62 | 63 | 65 | 68 | 69 | 73 | 76 | 77 | 80 |
| **Theta_s20** | 01 | 02 | 10 | 12 | 30 | 33 | 39 | 42 | 49 | 53 | 55 | 59 | 62 | 63 | 68 | 69 | 73 | 76 | 77 | 80 |
| **Theta_s40** | 01 | 02 | 11 | 12 | 19 | 27 | 30 | 33 | 35 | 38 | 39 | 42 | 49 | 54 | 62 | 63 | 69 | 73 | 76 | 77 |
| **ETS_s20** | 01 | 02 | 10 | 12 | 30 | 33 | 39 | 42 | 49 | 53 | 55 | 59 | 62 | 63 | 68 | 69 | 73 | 76 | 77 | 80 |
| **NPTS_s20** | 02 | 09 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 62 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 53 | 62 | 68 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 12, 62, 73
- **≥5/6 models**: (7 numbers) 02, 12, 33, 53, 62, 68, 73
- **≥4/6 models**: (16 numbers) 01, 02, 12, 33, 39, 42, 49, 53, 62, 63, 68, 69, 73, 76, 77, 80
- **≥3/6 models**: (23 numbers) 01, 02, 10, 11, 12, 27, 30, 33, 35, 39, 42, 49, 53, 55, 59, 62, 63, 68, 69, 73, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 62 | 6/6 ██████ |
| 68 | 5/6 █████ |
| 53 | 5/6 █████ |
| 33 | 5/6 █████ |
| 02 | 5/6 █████ |
| 01 | 4/6 ████ |
| 42 | 4/6 ████ |
| 69 | 4/6 ████ |
| 76 | 4/6 ████ |
| 77 | 4/6 ████ |
| 49 | 4/6 ████ |
| 80 | 4/6 ████ |
| 63 | 4/6 ████ |
| 39 | 4/6 ████ |
| 10 | 3/6 ███ |
| 55 | 3/6 ███ |
| 59 | 3/6 ███ |
| 30 | 3/6 ███ |
| 27 | 3/6 ███ |
| 11 | 3/6 ███ |
| 35 | 3/6 ███ |
| 20 | 2/6 ██ |
| 71 | 2/6 ██ |
| 25 | 2/6 ██ |
| 34 | 2/6 ██ |
| 46 | 2/6 ██ |
| 14 | 2/6 ██ |
| 26 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
