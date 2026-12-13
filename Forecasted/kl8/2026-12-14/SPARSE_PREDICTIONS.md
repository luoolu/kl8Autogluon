# KL8 Sparse Statistical Predictions — 2026-12-14

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2154 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 09 | 17 | 19 | 21 | 22 | 27 | 30 | 32 | 36 | 42 | 48 | 53 | 55 | 56 | 57 | 59 | 63 | 67 | 73 |
| **Theta_s20** | 04 | 09 | 13 | 17 | 19 | 21 | 22 | 23 | 27 | 35 | 36 | 42 | 48 | 49 | 53 | 56 | 57 | 59 | 67 | 77 |
| **Theta_s40** | 05 | 09 | 13 | 17 | 19 | 21 | 22 | 23 | 27 | 35 | 36 | 42 | 48 | 49 | 53 | 56 | 57 | 58 | 59 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 21 | 27 | 35 | 41 | 44 | 50 | 53 | 54 | 56 | 63 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (4 numbers) 09, 21, 27, 53
- **≥4/5 models**: (7 numbers) 09, 21, 27, 35, 53, 56, 77
- **≥3/5 models**: (17 numbers) 09, 17, 19, 21, 22, 27, 35, 36, 42, 48, 53, 56, 57, 59, 63, 73, 77
- **≥2/5 models**: (30 numbers) 02, 04, 07, 08, 09, 11, 12, 13, 17, 19, 21, 22, 23, 27, 35, 36, 42, 44, 48, 49, 53, 54, 56, 57, 59, 63, 67, 71, 73, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 27 | 5/5 █████ |
| 09 | 5/5 █████ |
| 21 | 5/5 █████ |
| 53 | 5/5 █████ |
| 56 | 4/5 ████ |
| 77 | 4/5 ████ |
| 35 | 4/5 ████ |
| 42 | 3/5 ███ |
| 22 | 3/5 ███ |
| 59 | 3/5 ███ |
| 19 | 3/5 ███ |
| 57 | 3/5 ███ |
| 17 | 3/5 ███ |
| 36 | 3/5 ███ |
| 73 | 3/5 ███ |
| 63 | 3/5 ███ |
| 48 | 3/5 ███ |
| 04 | 2/5 ██ |
| 67 | 2/5 ██ |
| 23 | 2/5 ██ |
| 13 | 2/5 ██ |
| 49 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |
| 08 | 2/5 ██ |
| 44 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
