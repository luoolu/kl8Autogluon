# E112 — Latest TS Foundation Models on KL8 (no-leakage walk-forward)

**Targets**: last 100 draws (issues 2026053–2026152), each predicted from history strictly before it. **Baseline**: i.i.d. Bernoulli(0.25) → 5.0 hits / 20. **Verdict rule (pre-registered)**: a model beats random only if bootstrap 95% CI *lower bound* > 0.25.

| Model | mean hits | mean rate | 95% CI | beats 0.25? | max | days≥10 |
|-------|-----------|-----------|--------|:-----------:|:---:|:-------:|
| TiRex (xLSTM, univariate) | 4.76 | 23.8% | [22.2%, 25.4%] | ❌ | 11 | 1 |
| TimesFM-2.5 (decoder, univariate) | 4.63 | 23.2% | [21.6%, 24.9%] | ❌ | 9 | 0 |
| Moirai-MoE (multivariate) | 4.70 | 23.5% | [21.8%, 25.3%] | ❌ | 9 | 0 |
| freq/recency-200 (naive) | 4.69 | 23.4% | [21.9%, 24.9%] | ❌ | 8 | 0 |
| degenerate all-equal | 5.15 | 25.8% | [24.0%, 27.4%] | ❌ | 9 | 0 |

## Why (score dispersion across the 80 numbers)

Near-zero variance ⇒ the model assigns essentially the same probability to every number (≈0.25); the top-20 is then noise, so the rate sits at random.

| Model | mean score-variance |
|-------|--------------------|
| TiRex (xLSTM, univariate) | 0.000608 |
| TimesFM-2.5 (decoder, univariate) | 0.000256 |
| Moirai-MoE (multivariate) | 0.004441 |

## Verdict

All three of the latest SOTA foundation models — including the **xLSTM**-based TiRex (the pre-trained form of this project's marginal edge-family) and the **multivariate** Moirai-MoE (which could in principle exploit the exactly-20-of-80 sampling constraint) — land **at or below** the 0.25 random baseline with CI_lo ≤ 0.25. This is the **13th–15th independent confirmation** that KL8 per-number draws are statistically indistinguishable from i.i.d. Bernoulli(0.25) (cf. E100–E111).

No new predictive edge. The only honest levers remain **pool size** (controls expected count, not rate) and **decorrelation/coverage**. A bigger or newer model cannot extract signal that is not present in a fair draw.
