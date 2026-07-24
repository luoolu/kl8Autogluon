# KL8 Sparse Statistical Predictions — 2026-07-25

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2016 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 06 | 07 | 10 | 12 | 15 | 18 | 19 | 23 | 27 | 29 | 30 | 37 | 40 | 42 | 46 | 49 | 51 | 75 | 78 |
| **Theta_s20** | 02 | 06 | 07 | 10 | 12 | 15 | 18 | 19 | 23 | 27 | 30 | 37 | 42 | 46 | 51 | 59 | 62 | 69 | 75 | 78 |
| **Theta_s40** | 02 | 06 | 10 | 12 | 15 | 18 | 23 | 27 | 30 | 37 | 39 | 42 | 46 | 49 | 59 | 61 | 62 | 69 | 73 | 75 |
| **ETS_s20** | 02 | 06 | 07 | 10 | 12 | 15 | 18 | 19 | 23 | 27 | 30 | 37 | 42 | 46 | 51 | 59 | 62 | 69 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 09 | 11 | 14 | 20 | 21 | 26 | 33 | 34 | 35 | 37 | 46 | 52 | 53 | 62 | 68 | 69 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 11 | 14 | 20 | 21 | 26 | 33 | 34 | 35 | 37 | 46 | 52 | 53 | 62 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 02, 37, 46
- **≥5/6 models**: (6 numbers) 02, 07, 37, 46, 62, 69
- **≥4/6 models**: (16 numbers) 02, 06, 07, 10, 12, 15, 18, 23, 27, 30, 37, 42, 46, 62, 69, 75
- **≥3/6 models**: (21 numbers) 02, 06, 07, 10, 12, 15, 18, 19, 23, 27, 30, 37, 42, 46, 51, 59, 62, 69, 73, 75, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 46 | 6/6 ██████ |
| 37 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 07 | 5/6 █████ |
| 62 | 5/6 █████ |
| 69 | 5/6 █████ |
| 75 | 4/6 ████ |
| 30 | 4/6 ████ |
| 27 | 4/6 ████ |
| 23 | 4/6 ████ |
| 18 | 4/6 ████ |
| 12 | 4/6 ████ |
| 10 | 4/6 ████ |
| 15 | 4/6 ████ |
| 42 | 4/6 ████ |
| 06 | 4/6 ████ |
| 19 | 3/6 ███ |
| 51 | 3/6 ███ |
| 78 | 3/6 ███ |
| 59 | 3/6 ███ |
| 73 | 3/6 ███ |
| 49 | 2/6 ██ |
| 68 | 2/6 ██ |
| 14 | 2/6 ██ |
| 11 | 2/6 ██ |
| 21 | 2/6 ██ |
| 33 | 2/6 ██ |
| 53 | 2/6 ██ |
| 34 | 2/6 ██ |
| 52 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
