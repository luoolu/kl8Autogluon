# KL8 Sparse Statistical Predictions — 2026-12-31

Models: AutoGluon TimeSeries — Theta + NPTS on EWM-smoothed targets

Training rows used: 2171 draws


Time index: KL8 issue ordinal (期号序位 — the rank of `issue`, not the raw issue number) with AutoGluon `freq=ns`

EWM spans: (10, 20, 40) (exponential smoothing of 0/1 binary occurrence)


## Top-20 by model

| Model | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 | #9 | #10 | #11 | #12 | #13 | #14 | #15 | #16 | #17 | #18 | #19 | #20 |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| **Theta_s10** | 04 | 08 | 10 | 19 | 23 | 29 | 34 | 35 | 43 | 52 | 56 | 63 | 64 | 65 | 68 | 70 | 72 | 74 | 76 | 80 |
| **Theta_s20** | 04 | 05 | 08 | 10 | 17 | 19 | 23 | 34 | 35 | 56 | 57 | 63 | 64 | 65 | 68 | 70 | 72 | 74 | 76 | 80 |
| **Theta_s40** | 04 | 05 | 09 | 10 | 17 | 19 | 23 | 31 | 34 | 35 | 44 | 48 | 49 | 56 | 57 | 63 | 65 | 70 | 76 | 80 |
| **NPTS_s20** | 02 | 07 | 08 | 09 | 11 | 12 | 27 | 35 | 44 | 50 | 52 | 53 | 54 | 56 | 57 | 59 | 63 | 71 | 73 | 77 |
| **NPTS_s40** | 02 | 07 | 08 | 09 | 11 | 12 | 15 | 27 | 35 | 44 | 51 | 52 | 53 | 54 | 59 | 63 | 71 | 73 | 77 | 80 |


## Cross-model consensus

- **≥5/5 models**: (2 numbers) 35, 63
- **≥4/5 models**: (5 numbers) 08, 35, 56, 63, 80
- **≥3/5 models**: (17 numbers) 04, 08, 09, 10, 19, 23, 34, 35, 44, 52, 56, 57, 63, 65, 70, 76, 80
- **≥2/5 models**: (34 numbers) 02, 04, 05, 07, 08, 09, 10, 11, 12, 17, 19, 23, 27, 34, 35, 44, 52, 53, 54, 56, 57, 59, 63, 64, 65, 68, 70, 71, 72, 73, 74, 76, 77, 80


## Frequency (in any model's top-20)

| Number | Models hitting it |
|--------|-------------------|
| 35 | 5/5 █████ |
| 63 | 5/5 █████ |
| 56 | 4/5 ████ |
| 08 | 4/5 ████ |
| 80 | 4/5 ████ |
| 65 | 3/5 ███ |
| 76 | 3/5 ███ |
| 70 | 3/5 ███ |
| 34 | 3/5 ███ |
| 23 | 3/5 ███ |
| 04 | 3/5 ███ |
| 19 | 3/5 ███ |
| 10 | 3/5 ███ |
| 52 | 3/5 ███ |
| 57 | 3/5 ███ |
| 09 | 3/5 ███ |
| 44 | 3/5 ███ |
| 64 | 2/5 ██ |
| 68 | 2/5 ██ |
| 74 | 2/5 ██ |
| 72 | 2/5 ██ |
| 17 | 2/5 ██ |
| 05 | 2/5 ██ |
| 27 | 2/5 ██ |
| 02 | 2/5 ██ |
| 12 | 2/5 ██ |
| 53 | 2/5 ██ |
| 07 | 2/5 ██ |
| 73 | 2/5 ██ |
| 71 | 2/5 ██ |


> Sparse statistical models use EWM-smoothed targets (not raw 0/1) to avoid
> the Croston-family degeneration of repeating the last draw.
> Theta_sN is in effect the EWM(span N) ranking (Spearman >= .996, E153); NPTS averages 5000 samples of the smoothed history.
> The Theta_sN rows are recency-weighted frequency rankings, and the NPTS pools overlap the LSTM pools well above chance (independent 20-number pools share 5 numbers on average), so none of these rows is an independent vote.
