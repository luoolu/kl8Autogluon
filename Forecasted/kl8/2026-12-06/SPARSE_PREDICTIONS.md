# KL8 Sparse Statistical Predictions — 2026-12-06

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2146 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 08 | 09 | 10 | 11 | 13 | 21 | 23 | 24 | 38 | 42 | 44 | 45 | 46 | 48 | 51 | 56 | 76 | 77 | 79 |
| **Theta_s20** | 05 | 08 | 09 | 10 | 11 | 13 | 14 | 17 | 23 | 25 | 35 | 44 | 45 | 46 | 48 | 49 | 53 | 56 | 77 | 79 |
| **Theta_s40** | 05 | 08 | 09 | 10 | 11 | 13 | 14 | 17 | 23 | 25 | 35 | 44 | 45 | 46 | 48 | 49 | 53 | 56 | 77 | 78 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 16 | 21 | 27 | 35 | 44 | 50 | 53 | 54 | 63 | 69 | 71 | 73 | 80 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (4 numbers) 08, 09, 11, 44
- **≥4/5 models**: (7 numbers) 08, 09, 11, 35, 44, 53, 77
- **≥3/5 models**: (16 numbers) 05, 08, 09, 10, 11, 13, 21, 23, 35, 44, 45, 46, 48, 53, 56, 77
- **≥2/5 models**: (32 numbers) 02, 05, 07, 08, 09, 10, 11, 12, 13, 14, 15, 17, 21, 23, 25, 27, 35, 44, 45, 46, 48, 49, 51, 53, 54, 56, 63, 71, 73, 77, 79, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 11 | 5/5 █████ |
| 08 | 5/5 █████ |
| 44 | 5/5 █████ |
| 09 | 5/5 █████ |
| 77 | 4/5 ████ |
| 53 | 4/5 ████ |
| 35 | 4/5 ████ |
| 13 | 3/5 ███ |
| 46 | 3/5 ███ |
| 10 | 3/5 ███ |
| 45 | 3/5 ███ |
| 48 | 3/5 ███ |
| 23 | 3/5 ███ |
| 05 | 3/5 ███ |
| 56 | 3/5 ███ |
| 21 | 3/5 ███ |
| 51 | 2/5 ██ |
| 79 | 2/5 ██ |
| 25 | 2/5 ██ |
| 14 | 2/5 ██ |
| 49 | 2/5 ██ |
| 17 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 63 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 54 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
