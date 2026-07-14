# KL8 Sparse Statistical Predictions — 2026-07-15

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2006 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 04 | 06 | 10 | 11 | 12 | 15 | 30 | 33 | 35 | 39 | 42 | 45 | 48 | 59 | 66 | 69 | 73 | 77 | 80 |
| **Theta_s20** | 01 | 06 | 10 | 11 | 12 | 15 | 30 | 33 | 35 | 39 | 42 | 59 | 61 | 66 | 69 | 72 | 73 | 76 | 77 | 80 |
| **Theta_s40** | 01 | 02 | 06 | 09 | 10 | 11 | 12 | 30 | 33 | 35 | 39 | 42 | 49 | 59 | 61 | 66 | 69 | 73 | 76 | 77 |
| **ETS_s20** | 01 | 06 | 10 | 11 | 12 | 15 | 30 | 33 | 35 | 39 | 42 | 59 | 61 | 66 | 69 | 72 | 73 | 76 | 77 | 80 |
| **NPTS_s20** | 02 | 09 | 11 | 12 | 13 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 46 | 52 | 53 | 54 | 68 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 11 | 12 | 13 | 14 | 20 | 25 | 26 | 27 | 33 | 34 | 35 | 46 | 53 | 54 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (6 numbers) 11, 12, 33, 35, 69, 73
- **≥5/6 models**: (6 numbers) 11, 12, 33, 35, 69, 73
- **≥4/6 models**: (16 numbers) 01, 06, 10, 11, 12, 30, 33, 35, 39, 42, 59, 66, 69, 73, 77, 80
- **≥3/6 models**: (20 numbers) 01, 02, 06, 10, 11, 12, 15, 30, 33, 35, 39, 42, 59, 61, 66, 69, 73, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 69 | 6/6 ██████ |
| 73 | 6/6 ██████ |
| 12 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 35 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 06 | 4/6 ████ |
| 42 | 4/6 ████ |
| 66 | 4/6 ████ |
| 10 | 4/6 ████ |
| 77 | 4/6 ████ |
| 80 | 4/6 ████ |
| 59 | 4/6 ████ |
| 39 | 4/6 ████ |
| 01 | 4/6 ████ |
| 30 | 4/6 ████ |
| 15 | 3/6 ███ |
| 61 | 3/6 ███ |
| 76 | 3/6 ███ |
| 02 | 3/6 ███ |
| 72 | 2/6 ██ |
| 09 | 2/6 ██ |
| 68 | 2/6 ██ |
| 53 | 2/6 ██ |
| 20 | 2/6 ██ |
| 14 | 2/6 ██ |
| 34 | 2/6 ██ |
| 71 | 2/6 ██ |
| 46 | 2/6 ██ |
| 25 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
