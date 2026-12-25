# KL8 Sparse Statistical Predictions — 2026-12-26

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2166 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 05 | 09 | 10 | 12 | 17 | 24 | 26 | 34 | 35 | 44 | 47 | 48 | 63 | 65 | 67 | 72 | 75 | 76 | 80 |
| **Theta_s20** | 04 | 05 | 09 | 10 | 12 | 17 | 24 | 34 | 35 | 44 | 48 | 56 | 57 | 63 | 65 | 67 | 72 | 75 | 76 | 80 |
| **Theta_s40** | 04 | 05 | 09 | 10 | 12 | 17 | 19 | 24 | 26 | 35 | 44 | 48 | 56 | 57 | 63 | 67 | 75 | 76 | 77 | 80 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 21 | 27 | 35 | 44 | 50 | 53 | 54 | 56 | 57 | 59 | 63 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 27 | 35 | 44 | 50 | 51 | 52 | 53 | 54 | 59 | 63 | 71 | 73 | 77 |


## Cross-model consensus

- **≥5/5 models**: (5 numbers) 09, 12, 35, 44, 63
- **≥4/5 models**: (5 numbers) 09, 12, 35, 44, 63
- **≥3/5 models**: (18 numbers) 04, 05, 09, 10, 12, 17, 24, 35, 44, 48, 56, 57, 63, 67, 75, 76, 77, 80
- **≥2/5 models**: (33 numbers) 02, 04, 05, 07, 08, 09, 10, 11, 12, 17, 24, 26, 27, 34, 35, 44, 48, 50, 53, 54, 56, 57, 59, 63, 65, 67, 71, 72, 73, 75, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 44 | 5/5 █████ |
| 35 | 5/5 █████ |
| 63 | 5/5 █████ |
| 09 | 5/5 █████ |
| 12 | 5/5 █████ |
| 10 | 3/5 ███ |
| 17 | 3/5 ███ |
| 76 | 3/5 ███ |
| 80 | 3/5 ███ |
| 04 | 3/5 ███ |
| 67 | 3/5 ███ |
| 24 | 3/5 ███ |
| 05 | 3/5 ███ |
| 75 | 3/5 ███ |
| 48 | 3/5 ███ |
| 57 | 3/5 ███ |
| 56 | 3/5 ███ |
| 77 | 3/5 ███ |
| 65 | 2/5 ██ |
| 34 | 2/5 ██ |
| 72 | 2/5 ██ |
| 26 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 53 | 2/5 ██ |
| 73 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 11 | 2/5 ██ |
| 08 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
