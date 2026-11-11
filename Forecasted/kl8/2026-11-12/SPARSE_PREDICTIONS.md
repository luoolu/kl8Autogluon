# KL8 Sparse Statistical Predictions — 2026-11-12

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2122 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 13 | 17 | 23 | 25 | 28 | 33 | 35 | 36 | 43 | 45 | 47 | 49 | 51 | 58 | 63 | 69 | 72 | 75 | 79 |
| **Theta_s20** | 02 | 05 | 07 | 13 | 17 | 23 | 25 | 33 | 34 | 35 | 36 | 43 | 45 | 47 | 49 | 58 | 63 | 69 | 72 | 75 |
| **Theta_s40** | 02 | 05 | 07 | 16 | 17 | 23 | 25 | 33 | 35 | 36 | 43 | 45 | 47 | 52 | 58 | 63 | 66 | 72 | 73 | 75 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 41 | 44 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 53 | 54 | 59 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (2 numbers) 35, 63
- **≥4/5 models**: (4 numbers) 02, 07, 35, 63
- **≥3/5 models**: (18 numbers) 02, 07, 08, 17, 23, 25, 33, 35, 36, 43, 45, 47, 51, 58, 63, 72, 73, 75
- **≥2/5 models**: (32 numbers) 02, 05, 07, 08, 11, 12, 13, 15, 17, 21, 23, 25, 27, 33, 35, 36, 43, 44, 45, 47, 49, 51, 53, 54, 58, 63, 69, 71, 72, 73, 75, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 63 | 5/5 █████ |
| 35 | 5/5 █████ |
| 07 | 4/5 ████ |
| 02 | 4/5 ████ |
| 23 | 3/5 ███ |
| 75 | 3/5 ███ |
| 45 | 3/5 ███ |
| 47 | 3/5 ███ |
| 43 | 3/5 ███ |
| 25 | 3/5 ███ |
| 36 | 3/5 ███ |
| 17 | 3/5 ███ |
| 58 | 3/5 ███ |
| 33 | 3/5 ███ |
| 08 | 3/5 ███ |
| 72 | 3/5 ███ |
| 51 | 3/5 ███ |
| 73 | 3/5 ███ |
| 49 | 2/5 ██ |
| 13 | 2/5 ██ |
| 69 | 2/5 ██ |
| 05 | 2/5 ██ |
| 27 | 2/5 ██ |
| 12 | 2/5 ██ |
| 53 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |
| 15 | 2/5 ██ |
| 21 | 2/5 ██ |
| 11 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
