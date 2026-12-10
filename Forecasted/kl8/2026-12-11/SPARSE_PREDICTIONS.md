# KL8 Sparse Statistical Predictions — 2026-12-11

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2151 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 09 | 14 | 19 | 22 | 23 | 26 | 27 | 35 | 42 | 46 | 49 | 56 | 57 | 58 | 59 | 70 | 74 | 75 | 76 |
| **Theta_s20** | 01 | 09 | 13 | 14 | 19 | 23 | 26 | 35 | 42 | 46 | 49 | 53 | 56 | 57 | 58 | 59 | 70 | 74 | 75 | 77 |
| **Theta_s40** | 05 | 09 | 13 | 14 | 17 | 19 | 23 | 25 | 26 | 35 | 44 | 46 | 49 | 53 | 56 | 58 | 59 | 70 | 75 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 41 | 50 | 53 | 54 | 62 | 63 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (2 numbers) 09, 35
- **≥4/5 models**: (4 numbers) 09, 35, 53, 77
- **≥3/5 models**: (16 numbers) 09, 14, 19, 23, 26, 27, 35, 46, 49, 53, 56, 58, 59, 70, 75, 77
- **≥2/5 models**: (33 numbers) 01, 02, 07, 08, 09, 11, 12, 13, 14, 15, 19, 21, 23, 26, 27, 35, 42, 44, 46, 49, 53, 54, 56, 57, 58, 59, 63, 70, 71, 73, 74, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 09 | 5/5 █████ |
| 35 | 5/5 █████ |
| 77 | 4/5 ████ |
| 53 | 4/5 ████ |
| 23 | 3/5 ███ |
| 49 | 3/5 ███ |
| 59 | 3/5 ███ |
| 19 | 3/5 ███ |
| 56 | 3/5 ███ |
| 70 | 3/5 ███ |
| 75 | 3/5 ███ |
| 27 | 3/5 ███ |
| 26 | 3/5 ███ |
| 58 | 3/5 ███ |
| 46 | 3/5 ███ |
| 14 | 3/5 ███ |
| 42 | 2/5 ██ |
| 74 | 2/5 ██ |
| 01 | 2/5 ██ |
| 57 | 2/5 ██ |
| 13 | 2/5 ██ |
| 44 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 63 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
