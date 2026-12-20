# KL8 Sparse Statistical Predictions — 2026-12-21

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2161 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 05 | 07 | 09 | 12 | 13 | 17 | 24 | 25 | 27 | 32 | 44 | 48 | 52 | 56 | 57 | 63 | 67 | 73 | 76 |
| **Theta_s20** | 04 | 05 | 07 | 09 | 12 | 13 | 17 | 19 | 24 | 27 | 31 | 44 | 48 | 52 | 56 | 57 | 63 | 67 | 73 | 76 |
| **Theta_s40** | 04 | 05 | 07 | 09 | 13 | 17 | 19 | 25 | 27 | 31 | 42 | 44 | 48 | 49 | 56 | 57 | 63 | 73 | 75 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 50 | 53 | 54 | 56 | 57 | 63 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 50 | 51 | 52 | 53 | 54 | 63 | 71 | 73 | 77 |


## Cross-model consensus

- **≥5/5 models**: (6 numbers) 07, 09, 27, 44, 63, 73
- **≥4/5 models**: (9 numbers) 07, 09, 12, 27, 44, 56, 57, 63, 73
- **≥3/5 models**: (16 numbers) 04, 05, 07, 09, 12, 13, 17, 27, 44, 48, 52, 56, 57, 63, 73, 77
- **≥2/5 models**: (32 numbers) 02, 04, 05, 07, 08, 09, 11, 12, 13, 15, 17, 19, 21, 24, 25, 27, 31, 35, 44, 48, 50, 52, 53, 54, 56, 57, 63, 67, 71, 73, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 73 | 5/5 █████ |
| 09 | 5/5 █████ |
| 44 | 5/5 █████ |
| 27 | 5/5 █████ |
| 63 | 5/5 █████ |
| 07 | 5/5 █████ |
| 57 | 4/5 ████ |
| 56 | 4/5 ████ |
| 12 | 4/5 ████ |
| 17 | 3/5 ███ |
| 48 | 3/5 ███ |
| 04 | 3/5 ███ |
| 52 | 3/5 ███ |
| 13 | 3/5 ███ |
| 05 | 3/5 ███ |
| 77 | 3/5 ███ |
| 24 | 2/5 ██ |
| 76 | 2/5 ██ |
| 67 | 2/5 ██ |
| 25 | 2/5 ██ |
| 19 | 2/5 ██ |
| 31 | 2/5 ██ |
| 02 | 2/5 ██ |
| 53 | 2/5 ██ |
| 71 | 2/5 ██ |
| 35 | 2/5 ██ |
| 11 | 2/5 ██ |
| 08 | 2/5 ██ |
| 50 | 2/5 ██ |
| 54 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
