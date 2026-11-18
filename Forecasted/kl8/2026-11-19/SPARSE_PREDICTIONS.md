# KL8 Sparse Statistical Predictions — 2026-11-19

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2129 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 08 | 14 | 18 | 25 | 28 | 31 | 35 | 45 | 48 | 52 | 53 | 57 | 58 | 59 | 63 | 69 | 71 | 77 | 78 | 80 |
| **Theta_s20** | 05 | 08 | 18 | 25 | 28 | 35 | 43 | 45 | 48 | 52 | 53 | 57 | 58 | 61 | 63 | 69 | 73 | 75 | 77 | 78 |
| **Theta_s40** | 05 | 08 | 16 | 18 | 23 | 25 | 28 | 35 | 43 | 45 | 48 | 52 | 58 | 61 | 63 | 69 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 44 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 11 | 12 | 15 | 21 | 27 | 28 | 35 | 39 | 44 | 51 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 08, 35, 63
- **≥4/5 models**: (6 numbers) 08, 28, 35, 53, 63, 73
- **≥3/5 models**: (17 numbers) 08, 18, 25, 28, 35, 45, 48, 52, 53, 58, 63, 69, 71, 73, 77, 78, 80
- **≥2/5 models**: (33 numbers) 02, 05, 07, 08, 11, 12, 15, 16, 18, 21, 25, 27, 28, 35, 43, 44, 45, 48, 51, 52, 53, 54, 57, 58, 61, 63, 69, 71, 73, 75, 77, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 63 | 5/5 █████ |
| 35 | 5/5 █████ |
| 08 | 5/5 █████ |
| 28 | 4/5 ████ |
| 53 | 4/5 ████ |
| 73 | 4/5 ████ |
| 48 | 3/5 ███ |
| 18 | 3/5 ███ |
| 58 | 3/5 ███ |
| 25 | 3/5 ███ |
| 78 | 3/5 ███ |
| 77 | 3/5 ███ |
| 69 | 3/5 ███ |
| 52 | 3/5 ███ |
| 80 | 3/5 ███ |
| 45 | 3/5 ███ |
| 71 | 3/5 ███ |
| 57 | 2/5 ██ |
| 75 | 2/5 ██ |
| 05 | 2/5 ██ |
| 61 | 2/5 ██ |
| 43 | 2/5 ██ |
| 16 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 07 | 2/5 ██ |
| 15 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
