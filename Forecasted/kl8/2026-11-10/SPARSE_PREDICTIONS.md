# KL8 Sparse Statistical Predictions — 2026-11-10

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2120 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 02 | 05 | 07 | 13 | 16 | 23 | 25 | 28 | 36 | 42 | 43 | 45 | 49 | 50 | 57 | 58 | 72 | 73 | 75 | 79 |
| **Theta_s20** | 02 | 05 | 07 | 13 | 16 | 23 | 25 | 36 | 42 | 43 | 45 | 47 | 49 | 50 | 58 | 61 | 72 | 73 | 75 | 78 |
| **Theta_s40** | 02 | 05 | 07 | 11 | 16 | 23 | 25 | 36 | 43 | 44 | 45 | 47 | 50 | 56 | 58 | 61 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 34 | 35 | 41 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 11 | 12 | 15 | 21 | 27 | 28 | 39 | 44 | 51 | 53 | 54 | 59 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 02, 07, 73
- **≥4/5 models**: (4 numbers) 02, 07, 50, 73
- **≥3/5 models**: (15 numbers) 02, 05, 07, 11, 16, 23, 25, 36, 43, 45, 50, 58, 72, 73, 75
- **≥2/5 models**: (34 numbers) 02, 05, 07, 08, 11, 12, 13, 15, 16, 21, 23, 25, 27, 28, 36, 42, 43, 44, 45, 47, 49, 50, 51, 53, 54, 58, 61, 63, 71, 72, 73, 75, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 02 | 5/5 █████ |
| 07 | 5/5 █████ |
| 73 | 5/5 █████ |
| 50 | 4/5 ████ |
| 25 | 3/5 ███ |
| 72 | 3/5 ███ |
| 45 | 3/5 ███ |
| 43 | 3/5 ███ |
| 05 | 3/5 ███ |
| 58 | 3/5 ███ |
| 36 | 3/5 ███ |
| 75 | 3/5 ███ |
| 16 | 3/5 ███ |
| 23 | 3/5 ███ |
| 11 | 3/5 ███ |
| 49 | 2/5 ██ |
| 42 | 2/5 ██ |
| 13 | 2/5 ██ |
| 28 | 2/5 ██ |
| 61 | 2/5 ██ |
| 78 | 2/5 ██ |
| 47 | 2/5 ██ |
| 44 | 2/5 ██ |
| 27 | 2/5 ██ |
| 12 | 2/5 ██ |
| 53 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |
| 15 | 2/5 ██ |
| 08 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
