# KL8 Sparse Statistical Predictions — 2026-07-17

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2008 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 06 | 09 | 11 | 12 | 15 | 25 | 30 | 33 | 34 | 45 | 55 | 57 | 62 | 69 | 72 | 73 | 78 | 80 |
| **Theta_s20** | 01 | 06 | 09 | 11 | 12 | 15 | 25 | 30 | 33 | 39 | 42 | 45 | 55 | 57 | 62 | 69 | 72 | 73 | 77 | 80 |
| **Theta_s40** | 01 | 02 | 06 | 09 | 11 | 12 | 27 | 30 | 33 | 38 | 39 | 42 | 57 | 62 | 66 | 69 | 72 | 73 | 77 | 80 |
| **ETS_s20** | 01 | 06 | 09 | 11 | 12 | 15 | 25 | 30 | 33 | 39 | 42 | 45 | 55 | 57 | 62 | 69 | 72 | 73 | 77 | 80 |
| **NPTS_s20** | 02 | 07 | 09 | 11 | 12 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 45 | 52 | 53 | 54 | 68 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 33 | 34 | 35 | 46 | 53 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 11, 12, 33, 69, 73
- **≥5/6 models**: (8 numbers) 09, 11, 12, 25, 33, 69, 73, 80
- **≥4/6 models**: (15 numbers) 01, 06, 09, 11, 12, 25, 30, 33, 45, 57, 62, 69, 72, 73, 80
- **≥3/6 models**: (22 numbers) 01, 02, 06, 09, 11, 12, 15, 25, 30, 33, 34, 39, 42, 45, 55, 57, 62, 69, 72, 73, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 69 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 80 | 5/6 █████ |
| 09 | 5/6 █████ |
| 25 | 5/6 █████ |
| 72 | 4/6 ████ |
| 45 | 4/6 ████ |
| 01 | 4/6 ████ |
| 57 | 4/6 ████ |
| 30 | 4/6 ████ |
| 06 | 4/6 ████ |
| 62 | 4/6 ████ |
| 15 | 3/6 ███ |
| 55 | 3/6 ███ |
| 34 | 3/6 ███ |
| 42 | 3/6 ███ |
| 77 | 3/6 ███ |
| 39 | 3/6 ███ |
| 02 | 3/6 ███ |
| 68 | 2/6 ██ |
| 53 | 2/6 ██ |
| 14 | 2/6 ██ |
| 35 | 2/6 ██ |
| 20 | 2/6 ██ |
| 71 | 2/6 ██ |
| 07 | 2/6 ██ |
| 03 | 1/6 █ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
