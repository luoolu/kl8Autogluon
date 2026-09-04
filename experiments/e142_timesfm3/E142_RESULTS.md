# E142 — TimesFM 3.0 on KL8 (zero-shot + LoRA fine-tuned, no-leakage walk-forward)

**Model**: `google/timesfm-3.0-pytorch` (330.7M params, released 2026-08-28). **Targets**: last 100 draws (issues 2026136–2026235), each predicted from history strictly before it. **Baseline**: i.i.d. Bernoulli(0.25) → 5.0 hits / 20. **Verdict rule (pre-registered)**: a variant beats random only if the bootstrap 95% CI *lower bound* > 0.25 — a point estimate above 0.25 is not enough.

**Fine-tuning**: LoRA (r=4, `all-linear`, ~0.62% trainable) trained once on the first 1955 draws (≤ issue 2026134), strictly before every target — so the adapter is leakage-free for all targets simultaneously.

| Variant | mean hits | mean rate | 95% CI | beats 0.25? | max | days≥10 |
|---------|-----------|-----------|--------|:-----------:|:---:|:-------:|
| TimesFM-3.0 zero-shot (univariate) | 5.22 | 26.1% | [24.5%, 27.7%] | ❌ | 10 | 1 |
| TimesFM-3.0 zero-shot (multivariate) | 4.65 | 23.2% | [21.8%, 24.8%] | ❌ | 9 | 0 |
| TimesFM-3.0 LoRA fine-tuned (univariate) | 4.92 | 24.6% | [23.1%, 26.2%] | ❌ | 9 | 0 |
| TimesFM-3.0 LoRA fine-tuned (multivariate) | 4.59 | 22.9% | [21.4%, 24.6%] | ❌ | 10 | 1 |
| freq/recency-200 (naive) | 4.92 | 24.6% | [22.9%, 26.4%] | ❌ | 10 | 1 |
| degenerate all-equal | 5.37 | 26.9% | [25.4%, 28.3%] | ✅ | 9 | 0 |

## Score dispersion across the 80 numbers

Near-zero variance ⇒ the model assigns essentially the same probability to every number (≈0.25); the top-20 is then decided by tie-break order rather than signal, so the hit rate sits at random.

| Variant | mean score-variance |
|---------|--------------------|
| TimesFM-3.0 zero-shot (univariate) | 0.000016 |
| TimesFM-3.0 zero-shot (multivariate) | 0.000069 |
| TimesFM-3.0 LoRA fine-tuned (univariate) | 0.000011 |
| TimesFM-3.0 LoRA fine-tuned (multivariate) | 0.000063 |

## Verdict

**NEGATIVE.** No TimesFM 3.0 variant clears the pre-registered bar. Neither **LoRA fine-tuning on KL8's own history** nor **native multivariate decoding** — the two capabilities TimesFM 3.0 adds over the 2.5 model tested in E112 — moves the hit rate off the 0.25 floor. The multivariate framing is the strongest available test of the *exactly-20-of-80* sampling constraint, and it too lands at random.

Fine-tuning was verified to actually run (non-zero gradients through the unwrapped `decode`, falling pinball loss) — the flat result is a property of the data, not a silently skipped training step.

This adds further independent confirmations that KL8 per-number draws are statistically indistinguishable from i.i.d. Bernoulli(0.25) (cf. E100–E141). The four variants ship as a **tracked signal stream only** and are **not** wired into SOTA pool selection.

The only honest levers remain **pool size** (controls expected count, not rate) and **decorrelation/coverage**. Rank #1 on fev-bench / TIME / GIFT-Eval does not transfer to a fair draw: there is no signal to be better at.

### ⚠️ Reality check — a zero-information control also cleared the bar

On this same window the control(s) `degenerate all-equal` passed CI_lo > 0.25 too. `degenerate all-equal` carries **no information whatsoever** — it emits a constant score vector, so its pool is the fixed set {1..20} on every single target.

That is the single most important line in this table. It shows a 100-draw window is short enough for a **provably signal-free** rule to produce a confidence interval excluding 0.25 by chance alone. So a passing CI on one window is necessary but nowhere near sufficient: any future variant that clears this bar must still survive replication on a disjoint window plus a split-half stability check (E104) before anyone calls it an edge. Read the TimesFM rows against this control, not against 0.25 in isolation.

> **Comparison to E112**: E112 measured TimesFM-**2.5** at 23.2% [21.6%, 24.9%] on an *earlier* 100-draw window. That is a reference point, not a paired test — the pre-registered bar here is absolute (CI_lo > 0.25), so the differing window does not affect the verdict.
