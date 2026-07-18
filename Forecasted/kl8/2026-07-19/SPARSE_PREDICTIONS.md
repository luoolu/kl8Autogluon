# KL8 Sparse Statistical Predictions — 2026-07-19

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2010 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 06 | 11 | 12 | 18 | 25 | 27 | 29 | 33 | 35 | 38 | 42 | 55 | 57 | 59 | 62 | 65 | 67 | 69 | 78 |
| **Theta_s20** | 01 | 06 | 11 | 12 | 18 | 23 | 25 | 27 | 30 | 33 | 35 | 38 | 42 | 55 | 57 | 59 | 62 | 69 | 73 | 78 |
| **Theta_s40** | 01 | 06 | 11 | 12 | 18 | 23 | 27 | 30 | 33 | 35 | 38 | 39 | 42 | 57 | 59 | 61 | 62 | 69 | 73 | 77 |
| **ETS_s20** | 01 | 06 | 11 | 12 | 18 | 23 | 25 | 27 | 30 | 33 | 35 | 38 | 42 | 55 | 57 | 59 | 62 | 69 | 73 | 78 |
| **NPTS_s20** | 02 | 09 | 10 | 11 | 12 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 45 | 46 | 52 | 53 | 62 | 68 | 69 | 71 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 12 | 14 | 20 | 25 | 27 | 33 | 34 | 35 | 46 | 52 | 53 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (5 numbers) 11, 12, 33, 35, 69
- **≥5/6 models**: (8 numbers) 11, 12, 25, 27, 33, 35, 62, 69
- **≥4/6 models**: (16 numbers) 01, 06, 11, 12, 18, 25, 27, 33, 35, 38, 42, 57, 59, 62, 69, 73
- **≥3/6 models**: (20 numbers) 01, 06, 11, 12, 18, 23, 25, 27, 30, 33, 35, 38, 42, 55, 57, 59, 62, 69, 73, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 69 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 27 | 5/6 █████ |
| 25 | 5/6 █████ |
| 62 | 5/6 █████ |
| 18 | 4/6 ████ |
| 01 | 4/6 ████ |
| 57 | 4/6 ████ |
| 06 | 4/6 ████ |
| 42 | 4/6 ████ |
| 59 | 4/6 ████ |
| 38 | 4/6 ████ |
| 73 | 4/6 ████ |
| 55 | 3/6 ███ |
| 78 | 3/6 ███ |
| 23 | 3/6 ███ |
| 30 | 3/6 ███ |
| 53 | 2/6 ██ |
| 68 | 2/6 ██ |
| 14 | 2/6 ██ |
| 34 | 2/6 ██ |
| 52 | 2/6 ██ |
| 02 | 2/6 ██ |
| 46 | 2/6 ██ |
| 71 | 2/6 ██ |
| 20 | 2/6 ██ |
| 10 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
