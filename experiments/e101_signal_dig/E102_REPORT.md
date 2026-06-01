# E102 — Signal-Gap Closure Synthesis

**Date:** 2026-05-30
**Inputs:** E101 signal-dig agents (hot-streak/markov2, triples/graph, set-frame leakage recheck) + multi-ticket more-hits optimizer
**Prior:** E101 proved KL8 per-number draws are i.i.d. Bernoulli(0.25). Only CI-proven directional picker is **AG_Chronos2 = 0.265 (CI_lo 0.252, n=136)**. Density family ~0.30 but n=10 (unproven).

---

## 1. Did any of the 3 closed gaps reveal real signal beating AG 0.265?

**No. All three gaps close negative.** None produces an OOS hit-rate whose CI lower bound clears even random 0.25, let alone the AG 0.265 ceiling.

| Gap | Best effect | OOS hit-rate | OOS CI_lo | perm_p | FDR-sig | Beats AG 0.265? |
|-----|-------------|--------------|-----------|--------|---------|-----------------|
| **Hot-streak / Markov-2** | lag1 P(drawn\|drawn@t-1) mean=0.2501 vs 0.25 marginal (diff +0.0001); streak hazard flat 0.250→0.285 only at L≥5 (n=179) | 0.2433 | **0.2183** | 0.005 | No (80 comparisons) | No — CI_lo < random |
| **Triples / graph** | best triple {11,38,71} lift 1.74× (z=4.03 raw) but perm_p=0.43 vs column-shuffle; 0/19600 FDR-sig | 0.2367 | **0.2192** | 0.43 | No (19600 comparisons) | No — CI_lo < random |
| **Set-frame leakage recheck** | M2's W10 logreg 0.273 → with n=140 + 1-draw embargo + per-step retrain | 0.2589 | **0.2446** | 0.11 | No | No — CI_lo < random |

**Key adjudications:**
- **Markov persistence is a mirage.** Lag-1 conditional draw probability equals the marginal to 4 decimals. The largest single-number deviation (#4, |diff| 0.053) is *anti*-persistent and dies under FDR over 80 comparisons. Lag-2 adds +0.002 — noise. The streak-hazard uptick at L≥5 rests on n=179 and does not survive.
- **Higher-order co-occurrence is noise.** The headline triple {11,38,71} looks strong at raw z=4.03 / lift 1.74×, but against a column-shuffle null its perm_p=0.43 — i.e. shuffled data produces equal-or-larger triples 43% of the time. Zero of 19,600 triples survive FDR. Graph communities likewise (best perm_p=0.12).
- **M2's set-frame "0.273" was sampling variance, not leakage.** The crucial control: with embargo=0 the score is 0.2586 — *identical* to the 1-draw-embargo 0.2589. If the original lift had been leakage, removing the embargo would have inflated it. It did not. The lift was variance over the original n=60; at n=140 it regresses to 0.2589 with CI_lo 0.2446 < 0.25 and perm_p=0.11. **Not real.**

---

## 2. Multi-ticket more-hits optimizer

This is the one **honestly useful, structural** result — but it is a buy-more-tickets mechanic, not an edge.

- **Optimal construction (k=3):** `AG-vote + NF-PatchTST + core20_cold5_25`
- **max-of-3 mean = 7.50 hits/day** [CI 6.4–8.5], n=10 days
- **vs single best pool** (core20_cold5_25, mean 6.9): **uplift +0.60 hits/day**
- **Saturation:** k=4 and k=5 add **zero** further max-of-k lift (flat at 7.50). Buying a 4th/5th differentiated ticket does not help.
- **Why this trio:** lowest mean pairwise Jaccard (0.166, most de-correlated) and highest union coverage (12.0/20). Union pool size ~52.

### Honest look-elsewhere caveat (load-bearing)
- **91 k-subsets searched** (35 at k=3, 35 at k=4, 21 at k=5). No multiple-testing correction applied to the +0.60.
- The 7.50 optimum is a **tie across 10+ combos**, all containing `core20_cold5_25` (the single-best pool). The specific AG-vote+PatchTST winner is statistically **indistinguishable** from its ties — chosen only on the de-correlation tiebreak.
- **n=10 days is tiny.** The max-of-3 CI [6.4, 8.5] **overlaps the single-best 6.9**, so the +0.60 uplift is **not statistically significant.**
- **Per-ticket expectation is unchanged at 6.9.** The "+0.60" is entirely the mechanical max-over-3-correlated-draws effect (you keep the best of 3 tickets each day), *not* per-ticket skill. EV per ticket does not improve; you are paying 3× cost for the order statistic.

---

## 3. Final "optimal picker" determination per objective

| Objective | Optimal pick | Metric | CI / status |
|-----------|-------------|--------|-------------|
| **Hit-rate (single ticket, CI-proven)** | **AG_Chronos2** | 0.265 hit-rate | **CI_lo 0.252 > 0.25, n=136 — only directionally-proven picker. Ceiling holds.** |
| **More-hits (multi-ticket, mechanical)** | **AG-vote + NF-PatchTST + core20_cold5_25, k=3** | max-of-3 mean 7.50 hits/day | CI [6.4, 8.5], n=10. Uplift +0.60 **not significant** (overlaps single-best 6.9). Pure buy-3 construction; saturates at k=3. |
| **Best-available short-horizon (single ticket, unproven)** | density family (e.g. `core20_cold5_25`) | ~0.30 / 6.9 hits | n=10 only, **CI not established** — use opportunistically, do not treat as proven edge. |

**Determination:** The AG 0.265 ceiling is **unbroken**. No new directional signal exists. For "more hits," the only honest lever is buying ≤3 maximally de-correlated tickets (saturates at 3) — a cost trade, not an edge.

---

## 4. MEMORY.md bullet

```
- [E102 — 3 signal gaps closed NEGATIVE, AG 0.265 ceiling holds](experiments/e101_signal_dig/E102_REPORT.md) — Markov/hot-streak (lag1 P=0.2501≈marginal, CI_lo 0.2183), triples/graph (best {11,38,71} lift 1.74× but perm_p=0.43, 0/19600 FDR), set-frame leakage recheck (M2's 0.273 was n=60 variance not leakage: embargo=0 control identical 0.2586, regresses to 0.2589 CI_lo 0.2446 at n=140) — **all CI_lo < 0.25 random**. KL8 confirmed i.i.d. Bernoulli(0.25); only CI-proven picker stays AG_Chronos2 0.265 (CI_lo 0.252, n=136). Multi-ticket more-hits: AG-vote+NF-PatchTST+core20_cold5_25 k=3 max-of-3 mean=7.50 (+0.60 vs single-best 6.9) but CI [6.4,8.5] overlaps 6.9 → NOT significant, saturates at k=3, per-ticket EV unchanged 6.9 (mechanical buy-3, not edge).
```
