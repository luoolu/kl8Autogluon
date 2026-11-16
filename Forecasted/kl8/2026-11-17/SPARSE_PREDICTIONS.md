# KL8 Sparse Statistical Predictions — 2026-11-17

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2127 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 01 | 17 | 18 | 23 | 25 | 28 | 35 | 45 | 48 | 49 | 52 | 53 | 58 | 61 | 62 | 63 | 68 | 69 | 75 | 78 |
| **Theta_s20** | 16 | 17 | 18 | 23 | 25 | 28 | 35 | 43 | 45 | 47 | 48 | 49 | 52 | 58 | 61 | 63 | 68 | 69 | 75 | 78 |
| **Theta_s40** | 07 | 16 | 17 | 23 | 25 | 35 | 43 | 45 | 47 | 48 | 52 | 58 | 61 | 63 | 68 | 69 | 72 | 73 | 75 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 44 | 50 | 51 | 53 | 54 | 63 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (2 numbers) 35, 63
- **≥4/5 models**: (2 numbers) 35, 63
- **≥3/5 models**: (18 numbers) 07, 16, 17, 23, 25, 35, 45, 48, 52, 53, 58, 61, 63, 68, 69, 73, 75, 78
- **≥2/5 models**: (36 numbers) 02, 07, 08, 09, 11, 12, 15, 16, 17, 18, 21, 23, 25, 27, 28, 35, 43, 44, 45, 47, 48, 49, 51, 52, 53, 54, 58, 61, 63, 68, 69, 71, 73, 75, 78, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 63 | 5/5 █████ |
| 35 | 5/5 █████ |
| 48 | 3/5 ███ |
| 58 | 3/5 ███ |
| 78 | 3/5 ███ |
| 69 | 3/5 ███ |
| 52 | 3/5 ███ |
| 45 | 3/5 ███ |
| 75 | 3/5 ███ |
| 61 | 3/5 ███ |
| 23 | 3/5 ███ |
| 25 | 3/5 ███ |
| 17 | 3/5 ███ |
| 68 | 3/5 ███ |
| 53 | 3/5 ███ |
| 16 | 3/5 ███ |
| 07 | 3/5 ███ |
| 73 | 3/5 ███ |
| 18 | 2/5 ██ |
| 28 | 2/5 ██ |
| 49 | 2/5 ██ |
| 43 | 2/5 ██ |
| 47 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 71 | 2/5 ██ |
| 15 | 2/5 ██ |
| 11 | 2/5 ██ |
| 09 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
