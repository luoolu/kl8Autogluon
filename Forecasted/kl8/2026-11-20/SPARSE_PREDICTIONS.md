# KL8 Sparse Statistical Predictions — 2026-11-20

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2130 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 08 | 09 | 12 | 17 | 18 | 23 | 25 | 26 | 28 | 35 | 44 | 48 | 49 | 53 | 57 | 58 | 63 | 77 | 78 |
| **Theta_s20** | 05 | 17 | 18 | 23 | 25 | 28 | 35 | 44 | 45 | 47 | 48 | 49 | 53 | 57 | 58 | 63 | 69 | 75 | 77 | 78 |
| **Theta_s40** | 05 | 09 | 17 | 18 | 23 | 25 | 35 | 43 | 44 | 45 | 47 | 48 | 52 | 53 | 57 | 58 | 63 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 41 | 44 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 28 | 39 | 44 | 51 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 44, 53, 63
- **≥4/5 models**: (5 numbers) 09, 35, 44, 53, 63
- **≥3/5 models**: (19 numbers) 05, 08, 09, 12, 17, 18, 23, 25, 28, 35, 44, 48, 53, 57, 58, 63, 73, 77, 78
- **≥2/5 models**: (33 numbers) 02, 05, 07, 08, 09, 11, 12, 15, 17, 18, 21, 23, 25, 27, 28, 35, 44, 45, 47, 48, 49, 51, 53, 54, 57, 58, 63, 71, 73, 75, 77, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 5/5 █████ |
| 63 | 5/5 █████ |
| 44 | 5/5 █████ |
| 35 | 4/5 ████ |
| 09 | 4/5 ████ |
| 57 | 3/5 ███ |
| 48 | 3/5 ███ |
| 18 | 3/5 ███ |
| 58 | 3/5 ███ |
| 25 | 3/5 ███ |
| 78 | 3/5 ███ |
| 05 | 3/5 ███ |
| 77 | 3/5 ███ |
| 12 | 3/5 ███ |
| 28 | 3/5 ███ |
| 17 | 3/5 ███ |
| 23 | 3/5 ███ |
| 08 | 3/5 ███ |
| 73 | 3/5 ███ |
| 49 | 2/5 ██ |
| 47 | 2/5 ██ |
| 75 | 2/5 ██ |
| 45 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 71 | 2/5 ██ |
| 07 | 2/5 ██ |
| 15 | 2/5 ██ |
| 54 | 2/5 ██ |
| 11 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
