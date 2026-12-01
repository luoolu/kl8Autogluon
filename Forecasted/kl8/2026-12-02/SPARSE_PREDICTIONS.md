# KL8 Sparse Statistical Predictions — 2026-12-02

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2142 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 06 | 14 | 17 | 25 | 30 | 40 | 44 | 45 | 46 | 48 | 49 | 50 | 53 | 55 | 56 | 70 | 71 | 77 | 78 |
| **Theta_s20** | 05 | 06 | 09 | 14 | 17 | 25 | 30 | 35 | 40 | 44 | 45 | 48 | 49 | 50 | 53 | 56 | 69 | 71 | 77 | 78 |
| **Theta_s40** | 05 | 07 | 09 | 14 | 17 | 25 | 30 | 35 | 44 | 45 | 48 | 49 | 50 | 53 | 56 | 58 | 63 | 69 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 41 | 50 | 52 | 53 | 54 | 63 | 69 | 71 | 73 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 39 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 80 |


## Cross-model consensus

- **≥5/5 models**: (1 numbers) 53
- **≥4/5 models**: (6 numbers) 09, 35, 44, 50, 53, 71
- **≥3/5 models**: (20 numbers) 05, 07, 09, 14, 17, 25, 30, 35, 44, 45, 48, 49, 50, 53, 56, 63, 69, 71, 77, 78
- **≥2/5 models**: (32 numbers) 02, 05, 06, 07, 08, 09, 11, 12, 14, 15, 17, 21, 25, 27, 30, 35, 40, 44, 45, 48, 49, 50, 52, 53, 54, 56, 63, 69, 71, 73, 77, 78


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 53 | 5/5 █████ |
| 44 | 4/5 ████ |
| 50 | 4/5 ████ |
| 71 | 4/5 ████ |
| 09 | 4/5 ████ |
| 35 | 4/5 ████ |
| 14 | 3/5 ███ |
| 78 | 3/5 ███ |
| 77 | 3/5 ███ |
| 17 | 3/5 ███ |
| 56 | 3/5 ███ |
| 30 | 3/5 ███ |
| 05 | 3/5 ███ |
| 25 | 3/5 ███ |
| 45 | 3/5 ███ |
| 48 | 3/5 ███ |
| 49 | 3/5 ███ |
| 69 | 3/5 ███ |
| 07 | 3/5 ███ |
| 63 | 3/5 ███ |
| 40 | 2/5 ██ |
| 06 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 73 | 2/5 ██ |
| 11 | 2/5 ██ |
| 54 | 2/5 ██ |
| 08 | 2/5 ██ |
| 15 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
