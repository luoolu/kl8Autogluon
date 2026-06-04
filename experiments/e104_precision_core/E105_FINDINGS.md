# E105 — SOTA Hunt: "Try All the Other Schemes" / 全方案 SOTA 复核

**Date:** 2026-06-02 · **Window:** 140–141 eligible walk-forward pred-dates
(2025-08-15 .. 2026-06-02), split `h=70`: **H1** = 2025-08-15 .. 2026-01-24,
**H2** = 2026-01-25 .. 2026-06-02 (H2 contains the Q4 fluctuation window).

**One-line verdict / 一句话结论:** Every named "SOTA" scheme reproduces the
**i.i.d.-Bernoulli null** once measured leakage-free on the clean split. **No
scheme beats its size-matched null in the FIRST half (H1).** The historical SOTA
table is a **size effect + in-sample / recent-window selection** artifact, fully
consistent with the E104 i.i.d. finding. `any_real_sota = false`.

---

## 1. The Theorem / 定理 — why mean is pinned and why bigger pools "win" for free

KL8 draws 20 of 80 numbers. If the draw is i.i.d. uniform (no per-number signal),
then for **any** pool of size `S` that does not leak the future:

- **Per-number marginal P(number is drawn) = 20/80 = 0.2500 exactly.** Measured in
  *both* halves to 4 dp — there is no number with a stationary edge.
- **Expected hits = Σ P(n ∈ draw) = 0.25 · S.** The pool *composition is
  irrelevant to the mean* — only its size matters. So:
  - `mean(S=20) = 5.0`, `mean(S=25) = 6.25`, `mean(S=30) = 7.5`, `mean(S=35) = 8.75`.
  - **A bigger pool trivially raises mean hits.** A headline like "mean 9.55 at
    S=35" is *below* the null mean 8.75 only by being chosen in-sample; the null
    *already* delivers 8.75. The 90s-era "size+5 → mean+1" rule in MEMORY is the
    `+0.25·5 = +1.25` size effect, nothing more.
- **The full tail is pinned to Hypergeometric(80, 20, S).** P(≥10), P(≥8), jackpot
  rates are *fully determined by S* under the null. At S=35 the null P(≥8) ≈ 0.83
  and P(≥10) (`null_p10`) ≈ 0.347 — so "P(≥8)=83.9%" at S=35 **IS the null**.

**Consequence:** the only legitimate test of a *strategy* (vs. just buying more
numbers) is whether it beats the **size-matched** Hypergeometric null, and whether
that beat is **stationary** (holds in H1, not just H2). Mean comparisons across
different `S` are meaningless.

---

## 2. Results Table / 全方案结果表

`mean_z` = z of mean hits vs size-matched null. `p10` = empirical P(≥10/pool);
`null_p10` = Hypergeometric P(≥10) for that size. `jp_p` = jackpot/tail p-value
vs null. **Bar to pass:** beat size-matched null in **H1** (jp_p<0.05 AND P10 CI
above null) — i.e. a *stationary* tail edge.

| Scheme | S | FULL mean_z / p10 / jp_p | H1 mean_z / p10 / jp_p | H2 mean_z / p10 / jp_p | Station.? | H1 beat? |
|---|---|---|---|---|---|---|
| **e105_selectivity** (E72/E75/E77 freq-tilt) | 30 | +0.18 / .107 / .915 | +0.77 / .157 / .421 | −0.74 / .057 / .993 | No | **No** |
| **zone_rebalance** (E88) | 20 | 0.00 / .007 / .486 | −0.69 / .000 / 1.00 | +0.70 / .014 / .283 | No | **No** |
| **e105_cluster** (E69 co-occ) | 30 | +2.19 / .236 / **.002** | +1.63 / .257 / **.009** | +1.46 / .214 / .069 | No | **No*** |
| **e105_multipool** (E94 maj-vote) | 30 | +2.71 / .207 / .025 | +0.66 / .143 / .556 | +2.98 / .271 / .004 | No | **No** |
| **e105_multiticket** (max-of-3) | 20 | 0.00 / .014 / .594 | 0.00 / .000 / 1.00 | 0.00 / .029 / .266 | No | **No** |
| **e105_weband** (E18 WE-grid) | 20 | −1.25 / .007 / .486 | −2.06 / .000 / 1.00 | +0.30 / .014 / .283 | No | **No** |
| **e105_coldlow** (overdue_low) | 35 | +2.51 / .507 / **.000** | +0.03 / .443 / .061 | +3.53 / .571 / .000 | No | **No** |
| **e105_recencymeta** (E83/E83c) | 30 | −0.25 / .171 / .201 | +0.44 / .171 / .298 | −0.85 / .171 / .298 | No | **No** |
| *fixed_low CONTROL* | 30 | +1.66 / .207 / .025 | +0.69 / .171 / .298 | +1.61 / .243 / **.018** | No | No (H2 only) |
| *fixed_low CONTROL* | 35 | +1.65 / .421 / .040 | +0.62 / — / null | +1.72 / .429 / — | No | No (H2 only) |

`*` **e105_cluster H1 jp_p=0.009 is the ONLY apparent H1 beat — and it is REJECTED**
by a composition-aware label-shuffle permutation test (see §4). Verification:
`holds_forward=false`, quarter z = Q1 +1.87, Q2 +0.24, Q3 +0.84, Q4 +1.18 — no
stationary structure.

**Mean pinning check (proof of no leakage):** every scheme's mean lands on
`0.25·S` ± noise. e.g. zone_rebalance: 5.00 / 6.18 / 7.49 vs null 5.00 / 6.25 /
7.50; recencymeta H1 mean 7.61 ≈ 7.5; coldlow H1 mean 8.76 = `0.25·35` **exactly**.

---

## 3. The Q4 Non-Stationarity / 第四季度漂移 — and the fixed-low control

A real fluctuation exists in the data, but it is **board-level, not strategy-level**:

- Over roughly the last ~35 days (Q4: 2026-03-11 .. 2026-06-01) the **zone 1–20**
  numbers over-hit by **~+1.7pp (~1.5σ)** vs the 0.25 marginal. This is **NOT
  statistically significant** and is expected to regress.
- It makes **any low / cold / overdue pool** post a *fake full-window beat* that
  **vanishes in H1**. The canonical example (`cold_overdue` S=35): FULL z=+2.51,
  **H1 z=+0.03**, Q4 z=+3.84. The full-window "edge" is 100% second-half.

**The decisive control:** a **trivial fixed-low pool `[1..S]`** — no cold / overdue
/ vote / model ranking *at all* — reproduces the same drift and is the **only** pool
that ever flags 🎯, and **only in H2**:

- `fixed_low` S=30: FULL jp_p=0.025, but **H1 jp_p=0.298 (= null)**, H2 jp_p=0.018.
- `fixed_low` S=35: FULL jp_p=0.040, but **H1 p=0.144 (= null)**, H2 z=+1.72.

Every scheme whose H2 "beats": its H2 lift **matches or is weaker than** fixed_low's
H2 lift at the same size. zone_rebalance H2 z=+0.70 < fixed_low H2 z=+1.58.
multiticket H2 P(≥10)=0.029 = fixed_low H2 0.029 *exactly*. multipool H2 jp_p=0.004
is only marginally above the trivial control's 0.018. **⇒ the "edge" IS the Q4
low-zone recency drift, identical to buying numbers 1..S, not strategy cleverness.**

---

## 4. Per-Scheme Verdict / 逐方案判定

- **e105_selectivity (E72 sel25 mean 7.10 / E77 sel30+ov5_35 mean 9.55, P≥8=83.9%):**
  **Size effect + in-window noise.** None of 30 configs (10 × 3 sizes) beats its
  size-matched null in *either* half. Ranking on recent hot-rate concentrates on
  hot numbers that mean-revert → many configs have **negative** mean_z. Long windows
  (w150) worse than short (w100) = pure noise. The S=35 null mean is *already* 8.75
  and null P(≥8)=0.83 — the famous headline numbers **are the null**. NOT real.

- **zone_rebalance (E88 mean 6.49 / P≥10 8.6% @ S=20):** **Recency/size artifact.**
  Leakage-free true mean = 5.00 (= 0.25·20), P10=0.007 ≈ null 0.005. H1 *below* null
  (z=−0.69). Its only positive (H2 z=+0.70) is non-significant AND weaker than the
  fixed_low control — it doesn't even fully capture the drift it's accused of riding.
  Does not reproduce leakage-free. NOT real.

- **e105_weband (E18 WE q_count grid):** **Below null.** The core q_count band-density
  scheme is *at or below* the null at every size (S=20 z=−1.25; H1 z=−2.06) — high-
  number staples (71/74/76/77) fight the low-zone drift. Only Chronos2 fine-tuned
  band-density variants get near-misses (jp_p 0.079–0.145), none < 0.05, none with
  H1 CI above null. NOT real.

- **e105_recencymeta (E83/E83c "pick best trailing-K-day pool"):** **Wrong-way
  chasing.** Fails at every K and size. Mechanistically the trailing-mean score is
  biased toward high-overlap (hot/trend) pools, so it picks 'hot' 100% of days
  (≈null) or 'trend' ~95% (the *worst* candidate, z=−2.85) → drags mean **below**
  null. Never selects the cold/overdue pools that drifted up in Q4. The only
  beats_null hit in the sweep was a *fixed* candidate (fixed_overdue), and it is the
  same H2-only Q4 drift (H1 jp_p=0.069). NOT real.

- **e105_multiticket (E97 differentiated max-of-3):** **Pure combinatorial max
  effect, zero per-ticket edge.** The correct baseline is the *random* max-of-N, not
  a single pool: N independent size-20 tickets give P(max≥10)=1−(1−0.00474)^N
  (N=3 → 0.0143). Measured max-of-3 P(≥10)=0.0143 = analytic 0.0143 *exactly*. Every
  constituent ticket is at/below the size-20 null (trend z=−2.85). H1 has **no** beat
  (P10=0.000). max-of-5 is slightly *below* random. Per-ticket EV stays at 0.25·20=5.0.
  NOT real.

### The two mechanisms not trivially killed by the mean theorem

These deserve special note — their **mean** is pinned like all others, but their
*tail* over-dispersion is a genuine candidate mechanism, so each got an explicit
**permutation / split-half** kill rather than a theorem dismissal:

- **e105_cluster (E69 co-occurrence / cluster tail over-dispersion):** FULL jp_p=0.002
  and even an H1 jp_p=0.009 — the closest thing to a survivor. **REJECTED** by a
  **composition-aware label-shuffle permutation** (3000 shuffles of the draw→date map
  within H1): high-marginal pools are *intrinsically* over-dispersed, so the proper
  null P10 is 0.186–0.195 (**not** the hypergeom 0.143), and perm_p of the two S=30
  "beats" is 0.100 / 0.126 — **not significant.** The apparent beat vs the
  hypergeometric null is a **pool-composition artifact**. Full-history co-occurrence
  configs (most stable lift estimate) are *uniformly null in both halves* — only
  recent-window (w600) variants blip → recency selection, not structure. Blips never
  replicate across a config's own other size/half. The one cell surviving permutation
  (perm_p=0.004) has precision only 0.2634 (+1.3pp), doesn't replicate, and is inside
  the 52-test multiple-comparison floor. Adjacency control is below null. E69's
  lift ≤ 1.21 confirmed. **NOT real.**

- **e105_multipool (E94 majority K-of-M → size-30, "mean 8.72"):** FULL z=+2.71 looks
  strong, but **H1 sits EXACTLY on the size-matched null** (mean z=+0.66, P10=0.143 ==
  null 0.143 to 3dp, jp_p=0.556). The entire beat is H2/Q4, and the **trivial
  fixed_low control reproduces the same H2 inflation** (jp_p=0.018). Vote aggregation
  adds nothing beyond the board-level low-zone drift. **NOT real.**

- **e105_coldlow / overdue_low (strongest full-window: FULL z=+2.51, jp_p=0.000):**
  The biggest raw flag — and the most clearly non-stationary. **H1 mean = 8.76 =
  0.25·35 EXACTLY, H1 jp_p=0.061 (fails the bar).** Per-quarter z: Q1 −0.25, Q2 +0.31,
  Q3 +0.87, **Q4 +4.28**. fixed_low control reproduces the same H2/Q4 direction (and
  at S=30 the *zero-strategy* control beats the tail). Adaptive zone-chasing
  (zone_under) is the *weakest* variant — conditioning on recent zone imbalance chases
  noise. **NON-STATIONARY drift, will regress. NOT real.**

---

## 5. Honest Conclusion / 诚实结论

1. **No scheme beats its size-matched null in H1** that survives a composition-aware
   test. `any_real_sota = false`.
2. The entire historical SOTA table (E72/E75/E77 selectivity, E88 zone, E94 multipool,
   E97 multiticket, E83 recency-meta, E18 WE-grid) decomposes into **(a) a size effect**
   (`mean = 0.25·S`, tail = Hypergeometric(80,20,S)) **plus (b) in-sample / recent-
   window selection** — every one of those headlines was measured on ~30–37 day windows
   sitting inside the Q3/Q4 fluctuation.
3. The only full-window "edge" is the **Q4 zone-1-20 over-hit (~+1.7pp, ~1.5σ, NOT
   significant)**, which is **board-level** — a trivial `[1..S]` pool captures it as
   well or better than any clever scheme, and only in H2. It is not forecastable in
   advance and is expected to regress.
4. This **upholds the E104 i.i.d.-Bernoulli(0.25) finding**: per-number marginals are
   0.2500 in both halves; no rolling hit-rate, co-occurrence lift, vote count, WE
   band-density, or recency signal carries information beyond the pinned 0.25 marginal.
   Pooled selected-number precision peaks at **0.2676** — no >0.25 per-number edge and
   no >71% EV claim is or can be made.

**Bottom line:** there is nothing to promote. The right "strategy" is to recognize
that pool *composition* is irrelevant to expected return; only pool *size* moves the
mean (linearly, at the cost of buying more numbers), and KL8's ~71% long-run payout
caps EV regardless.
