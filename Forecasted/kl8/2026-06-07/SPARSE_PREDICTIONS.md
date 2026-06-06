# KL8 Sparse Statistical Predictions — 2026-06-07

Models: AutoGluon TimeSeries — Theta + ETS + NPTS on EWM-smoothed targets

Training rows used: 1968 draws


Time index: original KL8 issue number (`issue`) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 03 | 04 | 06 | 07 | 10 | 11 | 12 | 14 | 24 | 27 | 38 | 39 | 40 | 45 | 50 | 52 | 66 | 75 | 77 |
| **Theta_s20** | 02 | 03 | 04 | 06 | 07 | 09 | 10 | 11 | 14 | 24 | 27 | 38 | 39 | 40 | 50 | 52 | 60 | 66 | 75 | 77 |
| **Theta_s40** | 02 | 04 | 09 | 10 | 11 | 12 | 14 | 24 | 27 | 33 | 38 | 39 | 50 | 52 | 53 | 57 | 60 | 66 | 75 | 77 |
| **ETS_s20** | 02 | 03 | 04 | 06 | 07 | 09 | 10 | 11 | 14 | 24 | 27 | 38 | 39 | 40 | 50 | 52 | 60 | 66 | 75 | 77 |
| **NPTS_s20** | 01 | 02 | 03 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 71 | 79 | 80 |
| **NPTS_s40** | 01 | 02 | 10 | 11 | 13 | 16 | 20 | 25 | 26 | 27 | 33 | 35 | 46 | 53 | 57 | 65 | 68 | 69 | 71 | 80 |


## Cross-model consensus

- **≥6/6 models**: (4 numbers) 02, 10, 11, 27
- **≥5/6 models**: (4 numbers) 02, 10, 11, 27
- **≥4/6 models**: (15 numbers) 02, 03, 04, 10, 11, 14, 24, 27, 38, 39, 50, 52, 66, 75, 77
- **≥3/6 models**: (23 numbers) 02, 03, 04, 06, 07, 09, 10, 11, 14, 24, 27, 33, 38, 39, 40, 50, 52, 53, 57, 60, 66, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 10 | 6/6 ██████ |
| 27 | 6/6 ██████ |
| 11 | 6/6 ██████ |
| 02 | 6/6 ██████ |
| 50 | 4/6 ████ |
| 38 | 4/6 ████ |
| 14 | 4/6 ████ |
| 77 | 4/6 ████ |
| 24 | 4/6 ████ |
| 52 | 4/6 ████ |
| 04 | 4/6 ████ |
| 03 | 4/6 ████ |
| 66 | 4/6 ████ |
| 39 | 4/6 ████ |
| 75 | 4/6 ████ |
| 07 | 3/6 ███ |
| 06 | 3/6 ███ |
| 40 | 3/6 ███ |
| 60 | 3/6 ███ |
| 09 | 3/6 ███ |
| 53 | 3/6 ███ |
| 33 | 3/6 ███ |
| 57 | 3/6 ███ |
| 12 | 2/6 ██ |
| 71 | 2/6 ██ |
| 01 | 2/6 ██ |
| 65 | 2/6 ██ |
| 80 | 2/6 ██ |
| 13 | 2/6 ██ |
| 16 | 2/6 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta/ETS forecast the smoothed probability trend; NPTS provides
> a non-parametric independent signal.
> These signals are **uncorrelated by construction with LSTM/xLSTM** — useful for fusion & diversity testing.
