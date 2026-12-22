# KL8 Sparse Statistical Predictions — 2026-12-23

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2163 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 05 | 09 | 10 | 12 | 17 | 24 | 25 | 26 | 28 | 43 | 44 | 47 | 48 | 54 | 57 | 63 | 67 | 72 | 75 | 76 |
| **Theta_s20** | 04 | 05 | 09 | 10 | 12 | 17 | 24 | 25 | 44 | 48 | 49 | 56 | 57 | 63 | 67 | 72 | 73 | 75 | 76 | 77 |
| **Theta_s40** | 04 | 05 | 09 | 10 | 12 | 13 | 14 | 17 | 19 | 24 | 25 | 44 | 48 | 49 | 56 | 57 | 63 | 75 | 76 | 77 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 50 | 52 | 53 | 54 | 56 | 63 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 21 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 59 | 63 | 71 | 73 | 77 |


## Cross-model consensus

- **≥5/5 models**: (4 numbers) 09, 12, 44, 63
- **≥4/5 models**: (5 numbers) 09, 12, 44, 63, 77
- **≥3/5 models**: (17 numbers) 05, 09, 10, 12, 17, 24, 25, 44, 48, 54, 56, 57, 63, 73, 75, 76, 77
- **≥2/5 models**: (32 numbers) 02, 04, 05, 07, 08, 09, 10, 11, 12, 15, 17, 21, 24, 25, 27, 35, 44, 48, 49, 52, 53, 54, 56, 57, 63, 67, 71, 72, 73, 75, 76, 77


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 12 | 5/5 █████ |
| 44 | 5/5 █████ |
| 63 | 5/5 █████ |
| 09 | 5/5 █████ |
| 77 | 4/5 ████ |
| 17 | 3/5 ███ |
| 57 | 3/5 ███ |
| 76 | 3/5 ███ |
| 10 | 3/5 ███ |
| 24 | 3/5 ███ |
| 05 | 3/5 ███ |
| 25 | 3/5 ███ |
| 54 | 3/5 ███ |
| 75 | 3/5 ███ |
| 48 | 3/5 ███ |
| 56 | 3/5 ███ |
| 73 | 3/5 ███ |
| 72 | 2/5 ██ |
| 67 | 2/5 ██ |
| 04 | 2/5 ██ |
| 49 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 53 | 2/5 ██ |
| 07 | 2/5 ██ |
| 71 | 2/5 ██ |
| 35 | 2/5 ██ |
| 11 | 2/5 ██ |
| 08 | 2/5 ██ |
| 21 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
