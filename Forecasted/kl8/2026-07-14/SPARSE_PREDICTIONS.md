# KL8 Sparse Statistical Predictions — 2026-07-14

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2005 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 03 | 06 | 09 | 10 | 11 | 12 | 25 | 33 | 42 | 55 | 57 | 59 | 66 | 68 | 69 | 72 | 73 | 76 | 77 |
| **Theta_s20** | 01 | 06 | 09 | 10 | 11 | 12 | 25 | 33 | 39 | 42 | 49 | 55 | 57 | 59 | 62 | 69 | 72 | 73 | 76 | 77 |
| **Theta_s40** | 01 | 02 | 09 | 10 | 11 | 12 | 27 | 30 | 33 | 39 | 42 | 49 | 54 | 59 | 62 | 69 | 72 | 73 | 76 | 77 |
| **ETS_s20** | 01 | 06 | 09 | 10 | 11 | 12 | 25 | 33 | 39 | 42 | 49 | 55 | 57 | 59 | 62 | 69 | 72 | 73 | 76 | 77 |
| **NPTS_s20** | 02 | 08 | 09 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 33 | 34 | 35 | 46 | 53 | 54 | 62 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 41 | 46 | 53 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 11, 12, 33, 73
- **≥5/6 models**: (7 numbers) 09, 11, 12, 25, 33, 69, 73
- **≥4/6 models**: (15 numbers) 01, 09, 10, 11, 12, 25, 33, 42, 59, 62, 69, 72, 73, 76, 77
- **≥3/6 models**: (22 numbers) 01, 02, 06, 09, 10, 11, 12, 25, 33, 39, 42, 49, 55, 57, 59, 62, 68, 69, 72, 73, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 69 | 5/6 █████ |
| 09 | 5/6 █████ |
| 25 | 5/6 █████ |
| 10 | 4/6 ████ |
| 77 | 4/6 ████ |
| 59 | 4/6 ████ |
| 01 | 4/6 ████ |
| 72 | 4/6 ████ |
| 42 | 4/6 ████ |
| 76 | 4/6 ████ |
| 62 | 4/6 ████ |
| 06 | 3/6 ███ |
| 57 | 3/6 ███ |
| 68 | 3/6 ███ |
| 55 | 3/6 ███ |
| 49 | 3/6 ███ |
| 39 | 3/6 ███ |
| 02 | 3/6 ███ |
| 27 | 2/6 ██ |
| 54 | 2/6 ██ |
| 53 | 2/6 ██ |
| 35 | 2/6 ██ |
| 20 | 2/6 ██ |
| 71 | 2/6 ██ |
| 26 | 2/6 ██ |
| 14 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
