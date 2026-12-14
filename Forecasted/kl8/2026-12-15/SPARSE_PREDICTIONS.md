# KL8 Sparse Statistical Predictions — 2026-12-15

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2155 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 05 | 06 | 07 | 09 | 17 | 19 | 22 | 27 | 36 | 37 | 42 | 56 | 57 | 59 | 67 | 73 | 74 | 75 | 77 |
| **Theta_s20** | 04 | 05 | 06 | 09 | 17 | 19 | 21 | 22 | 27 | 36 | 42 | 48 | 53 | 56 | 57 | 59 | 67 | 74 | 75 | 77 |
| **Theta_s40** | 04 | 05 | 09 | 13 | 17 | 19 | 22 | 23 | 27 | 35 | 42 | 44 | 48 | 49 | 53 | 56 | 57 | 59 | 75 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 21 | 27 | 35 | 44 | 50 | 52 | 53 | 54 | 56 | 63 | 69 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (3 numbers) 09, 27, 77
- **≥4/5 models**: (5 numbers) 09, 27, 53, 56, 77
- **≥3/5 models**: (19 numbers) 04, 05, 07, 09, 17, 19, 21, 22, 27, 35, 42, 44, 53, 56, 57, 59, 73, 75, 77
- **≥2/5 models**: (32 numbers) 02, 04, 05, 06, 07, 08, 09, 11, 12, 17, 19, 21, 22, 27, 35, 36, 42, 44, 48, 52, 53, 54, 56, 57, 59, 63, 67, 71, 73, 74, 75, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 77 | 5/5 █████ |
| 27 | 5/5 █████ |
| 09 | 5/5 █████ |
| 56 | 4/5 ████ |
| 53 | 4/5 ████ |
| 42 | 3/5 ███ |
| 22 | 3/5 ███ |
| 04 | 3/5 ███ |
| 17 | 3/5 ███ |
| 59 | 3/5 ███ |
| 19 | 3/5 ███ |
| 57 | 3/5 ███ |
| 05 | 3/5 ███ |
| 73 | 3/5 ███ |
| 07 | 3/5 ███ |
| 75 | 3/5 ███ |
| 21 | 3/5 ███ |
| 35 | 3/5 ███ |
| 44 | 3/5 ███ |
| 06 | 2/5 ██ |
| 74 | 2/5 ██ |
| 36 | 2/5 ██ |
| 67 | 2/5 ██ |
| 48 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 71 | 2/5 ██ |
| 11 | 2/5 ██ |
| 63 | 2/5 ██ |
| 08 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
