# KL8 Sparse Statistical Predictions — 2026-07-18

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 2009 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 11 | 12 | 15 | 18 | 21 | 23 | 25 | 27 | 33 | 38 | 44 | 61 | 62 | 65 | 67 | 69 | 72 | 75 | 80 |
| **Theta_s20** | 01 | 09 | 11 | 12 | 15 | 23 | 25 | 27 | 30 | 33 | 38 | 44 | 61 | 62 | 65 | 67 | 69 | 72 | 73 | 80 |
| **Theta_s40** | 01 | 02 | 09 | 11 | 12 | 18 | 23 | 25 | 27 | 30 | 33 | 38 | 39 | 44 | 61 | 62 | 69 | 72 | 73 | 77 |
| **ETS_s20** | 01 | 09 | 11 | 12 | 15 | 23 | 25 | 27 | 30 | 33 | 38 | 44 | 61 | 62 | 65 | 67 | 69 | 72 | 73 | 80 |
| **NPTS_s20** | 02 | 07 | 09 | 11 | 14 | 20 | 21 | 25 | 33 | 34 | 35 | 45 | 46 | 50 | 52 | 53 | 54 | 68 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 10 | 11 | 14 | 20 | 25 | 26 | 33 | 34 | 35 | 46 | 52 | 53 | 54 | 68 | 69 | 71 | 73 | 80 |


## Cross-model consensus

- **≥6/6 models**: (3 numbers) 11, 25, 33
- **≥5/6 models**: (5 numbers) 11, 25, 33, 69, 73
- **≥4/6 models**: (15 numbers) 09, 11, 12, 23, 25, 27, 33, 38, 44, 61, 62, 69, 72, 73, 80
- **≥3/6 models**: (21 numbers) 01, 02, 09, 11, 12, 15, 23, 25, 27, 30, 33, 38, 44, 61, 62, 65, 67, 69, 72, 73, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 11 | 6/6 ██████ |
| 25 | 6/6 ██████ |
| 33 | 6/6 ██████ |
| 69 | 5/6 █████ |
| 73 | 5/6 █████ |
| 62 | 4/6 ████ |
| 12 | 4/6 ████ |
| 38 | 4/6 ████ |
| 27 | 4/6 ████ |
| 23 | 4/6 ████ |
| 44 | 4/6 ████ |
| 61 | 4/6 ████ |
| 80 | 4/6 ████ |
| 72 | 4/6 ████ |
| 09 | 4/6 ████ |
| 67 | 3/6 ███ |
| 65 | 3/6 ███ |
| 15 | 3/6 ███ |
| 01 | 3/6 ███ |
| 30 | 3/6 ███ |
| 02 | 3/6 ███ |
| 18 | 2/6 ██ |
| 21 | 2/6 ██ |
| 68 | 2/6 ██ |
| 53 | 2/6 ██ |
| 14 | 2/6 ██ |
| 35 | 2/6 ██ |
| 34 | 2/6 ██ |
| 52 | 2/6 ██ |
| 20 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
