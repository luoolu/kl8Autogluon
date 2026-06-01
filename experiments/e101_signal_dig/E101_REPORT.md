# E101 — Signal Dig + Model Audit (Final Report)

Date: 2026-05-30 · Target draw: issue 2026140 (2026-05-30, Saturday)

## 1. VERDICT

**No new signal survived adversarial verification. The ceiling is confirmed.** Eight independent
signal-mining agents (temporal/overdue, pairwise co-occurrence, drift/recency, periodicity/calendar,
aggregate combinatorics, set echo, conditional/interaction, omnibus randomness + prize-meta) and four
model agents (per-number tabular GBM, multi-label set framing, 29-config adaptive exploiter sweep,
LSTM-family re-test + multi-ticket) all returned **noise**. Across the suite: **0 dimensions cleared
the necessary out-of-sample bar (bootstrap CI lower bound > 0.25)** under causal walk-forward, and the
few raw "wins" (W10 logreg 0.2733, zoneskew conditional 0.2742, dow-freq 0.2608) every one failed
BH-FDR / permutation null, or collapsed to ~0.244 at honest sample sizes (n_test 240/480). Critically,
the M4 re-test of the **E100 LSTM/density edge does NOT replicate**: on 10 actually-scored days the
48-config family day-level mean is 5.07 hits (CI [4.29, 5.82], paired t = 0.16 vs random 5.0) — the
prior "~6.4 hits, t≈3.5" was a small-sample artifact. KL8 remains statistically indistinguishable from
i.i.d. Bernoulli(0.25) per number on every axis tested. The only real lever remains the mechanical
**pool-size effect** (and the **max-over-k-tickets** effect for "more hits"), not any predictive signal.

## 2. Dimensions / Models Tested

| # | Dimension / Model | Agent | Tests | Best OOS hit-rate (CI_lo) | FDR sig? | Perm p | Verdict |
|---|-------------------|-------|-------|---------------------------|----------|--------|---------|
| S1 | temporal / overdue | temporal-overdue | 9 | 0.2517 (0.2317) | no | 0.0500 | **noise** |
| S2 | pairwise co-occurrence | M-pairwise | 3 | 0.2425 (0.2208) | no | 1.000 | **noise** |
| S3 | drift / recency | M-drift | 171 | 0.245 (0.2233) | no | 0.678 | **noise** |
| S4 | periodicity / calendar | periodicity-calendar | 4 | 0.2608 (0.2408) | no | 0.144 | **noise** |
| S5 | aggregate combinatorics | M-aggregate | 14 | 0.2462 (—) | no | 0.068 | **noise** |
| S6 | set echo | set-echo | 76 | 0.255 (0.235) | no | 0.822 | **noise** |
| S7 | conditional / interaction | conditional-interaction | 8 | 0.2437 (0.2327) | no | 0.082 | **noise** |
| S8 | omnibus + prize-meta | omnibus-randomness | 8 | — (GoF passes null) | no | 0.309 | **noise** |
| M1 | per-number tabular GBM | M-headline | 60d WF | 0.24 (0.22) | — | AUC 0.490 | **noise** |
| M2 | multi-label set framing | M-multilabel | 9 cfg | 0.2733 (0.2525)\* | no (BH) | 0.019/0.029 | **noise** |
| M3 | adaptive exploiter sweep | M-sweep | 29 cfg | 0.2517 (0.2317) | no (Bonf 0.2207) | — | **noise** |
| M4 | LSTM re-test + multi-ticket | M-lstm | 10d / 48 cfg | 5.07 hits day-level (CI_lo 0.214) | — | t=0.16 | **noise** |

\* M2 W10/logreg is the single config with raw CI_lo > 0.25, but it fails BH-FDR across the 9-config
sweep and does not beat the AG ceiling — not promotable.

## 3. Honest size-20 Ceiling Statement

- **Random size-20 ticket:** hit-rate **0.25** (5.0 / 20 expected).
- **AutoGluon (production reference):** ~**0.265** — the only construction with a (slim, size-effect-adjacent)
  edge over random; unchanged by E101.
- **LSTM/density family AFTER M4 re-test:** **NOT robust — small-sample artifact.** On 10 actually-scored
  days the 48-config family day-level mean is **5.07 hits** (rate 0.2534, CI_lo 0.214, paired t = 0.16 vs
  random). The best-of-48 single config (h64_w7, 5.5) is selection-biased and its CI still includes 5.0.
  The E100 "9-day t≈3.5, ~6.4 hits" claim does **not** replicate on scored predictions and should be
  treated as having collapsed to random. Jackknife shows no single day drives the result (range 4.89–5.30).
- **Net:** size-20 ceiling stays at random 0.25 / AG ~0.265. No E101 construction clears CI_lo > 0.25.

## 4. Recommendation — Construction for 2026-05-30 (issue 2026140)

Because no new edge survived, **pivot to the best-validated existing construction**, not to any E101 pool.

**A) Best verified single pool (density / mean-hit):** use the standing production SOTA from the existing
pipeline — **E94 `multi_majority_K3_of_M7`** (size ~31, mean 8.72, P(≥8) 71.9%, P(≥10) 31.2%) for the
size-30 tier, or **E88 `zone24_...mean_20`** (size-20, mean 6.49, density 32.4%, P(≥10) 8.6%) if a tight
20-pool is required. These remain the Pareto-validated picks; E101 produced nothing that dominates them.

**B) De-correlated max-of-3 multi-ticket ("more hits" path).** This is the only "more hits" mechanism with
support — it is the mechanical max-over-3-draws effect (M4: max-of-3 mean 6.3 vs best single 6.0, +0.3,
union coverage 11.9/20), **not a per-ticket edge**, but it is the honest way to raise realized max hits.
Use three de-correlated category tickets (mean pairwise Jaccard ~0.13): **AutoGluon ⊕ NeuralForecast ⊕ xLSTM**.

E101 model agents emitted these top-20 pools for issue 2026140 (reported for completeness — **no demonstrated
edge over a random size-20 ticket**, so treat as diagnostic, not as the primary recommendation):

- **M1 (tabular GBM):** `1 3 10 15 18 23 27 35 36 37 38 40 47 55 60 67 72 74 75 76`
- **M3 (recency_all sweep):** `2 7 9 11 12 14 15 16 21 27 34 50 52 53 54 57 63 69 71 73`
- **M2 (W10 logreg set-frame):** `2 3 8 15 17 25 27 28 38 40 42 46 54 55 57 60 61 72 73 74`

**Action:** Buy the production SOTA pool (A) as the primary ticket; if playing multi-ticket for max-hits
variance, build the AG/NF/xLSTM de-correlated triple (B). Do **not** promote any E101 pool to SOTA.
KL8 long-run return rate ≈71% — every construction is net-negative EV; this is entertainment-grade variance
shaping, not an investment edge.

## 5. One-line bullet for project MEMORY.md

```
- [E101 — 8-dimension signal dig + 4-model audit (ALL NEGATIVE, ceiling reconfirmed)](project_e101_signal_dig.md) — 用户指令深挖任意新信号. 8 个独立维度 (temporal/overdue, pairwise, drift/recency, periodicity/calendar, aggregate-combinatorics, set-echo, conditional-interaction, omnibus+prize-meta) + 4 个模型 (tabular GBM AUC 0.490, multi-label set-frame, 29-config exploiter sweep, LSTM 重测) **全部 noise**: 0 维度在因果 walk-forward 下 CI_lo>0.25, 所有 raw win 死于 BH-FDR/permutation 或在 n_test 240/480 塌回 ~0.244. **关键: E100 LSTM/density edge 不复现** — 10 个真实评分日 48-config 家族 day-level mean=5.07 (t=0.16 vs random), 之前 "t≈3.5/~6.4 hits" 是小样本伪影. KL8 = i.i.d. Bernoulli(0.25), 唯一杠杆仍是 pool-size 效应 + max-over-3-tickets (max-of-3 6.3 vs single 6.0, +0.3 机械效应非 per-ticket edge). 不上 SOTA, 回退 E94 multi_K3/E88 zone24. artifacts: experiments/e101_signal_dig/.
```
