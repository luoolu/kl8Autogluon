# E143 — "The 10 numbers most likely to hit the jackpot in the next 30 draws"

**Data**: 2056 draws, issues 2020001–2026235. Reproduce with
`.venv/bin/python experiments/e143_jackpot_10/analyze.py` → `e143_results.json`.

---

## Part 1 — the probability is a constant. There is nothing to optimise.

For a 20-of-80 draw, the probability that a chosen 10-number set is fully contained
in the drawn 20 is

```
P = C(70,10) / C(80,20) = C(20,10) / C(80,10) = 1.122119e-07
```

Both formulations were evaluated independently and agree to machine precision.

| Quantity | Value |
|---|---|
| P(10 of 10), one draw | **1.122119e-07 = 1 in 8,911,711** |
| P(at least one jackpot in 30 draws), 1 ticket/draw | **3.366e-06 = 1 in 297,058** |
| Depends on *which* 10 numbers you choose | **No** — the expression contains only the set size |

Scoring the same 2056 historical draws against four deliberately opposite 10-sets:

| 10-set | mean hits /10 | i.i.d. expectation | full-10 hits observed | expected |
|---|---|---|---|---|
| hottest-10 (all history) | 2.6561 | 2.50 | 0 | 0.0002 |
| coldest-10 (all history) | 2.3439 | 2.50 | 0 | 0.0002 |
| 1..10 (constant) | 2.5302 | 2.50 | 0 | 0.0002 |
| random-10 (seeded) | 2.4864 | 2.50 | 0 | 0.0002 |

> ⚠️ **The hot/cold spread is an in-sample selection artifact, not an edge.** The
> "hottest" set was chosen *using the very draws it is then scored on*, so it is
> guaranteed to sit above 2.50 and the "coldest" below it — by construction, and
> symmetrically (+0.156 / −0.156). This is E106's headline-selection artifact in
> its purest form. Every no-leakage test in this project (E100–E142) finds hot,
> cold and overdue rankings at 0.25 out of sample.

In 2056 draws no 10-set has ever been fully hit, against an expectation of 0.0002
occurrences — consistent with the 1-in-8.9-million figure.

## Part 2 — what a pick *can* legitimately change: payout dilution

The prize is shared among that draw's winners. E139 established that KL8 winner
counts are wildly overdispersed: the **draws** are uniform but the **betting** is
not, so players crowd onto certain patterns. Avoiding a crowded pattern does not
change P(win) at all; it raises the expected payout *conditional on* winning.

Re-tested here on current data — Pearson r between the drawn set's longest
consecutive run and the winner counts, with a 20,000-shuffle permutation p **and**
a per-quarter sign-stability check (E138: a permutation p alone cannot establish a
signal):

| Winner count | r | perm p | per-quarter r | sign-stable | var/mean | verdict |
|---|---|---|---|---|---|---|
| 选十中10 (jackpot) | +0.0927 | 0.00020 | 0.041 / 0.191 / 0.064 / 0.159 | ✅ | 8.03 | usable |
| 选十中9 | +0.0887 | 0.00115 | 0.072 / 0.198 / 0.126 / 0.257 | ✅ | 712.3 | usable |

Both are **positive and stable in all four quarters**: draws containing long
consecutive runs produce *more* winners, i.e. bettors systematically over-pick
consecutive numbers. `var/mean` of 8.0 (jackpot tier) reproduces E139's
overdispersion finding — Poisson would give 1.0.

This is a statement about **other players**, not about the balls. It survives
because it is a fact about human betting behaviour, which is genuinely
non-uniform, unlike the draw.

## Recommended 10

```
07  16  23  31  39  45  54  56  64  70
```

| Property | Value | Why |
|---|---|---|
| longest consecutive run | 1 | avoids the one stability-surviving crowding pattern |
| numbers per decade | 1,1,1,2,1,2,2,0 | defeats bet-slip "column" picks |
| count ≤ 31 | 4 | neither a birthday set nor a conspicuous anti-birthday one |
| sum | 405 | exactly the 10-number expectation (80+1)/2 × 10 |
| **P(jackpot)** | **1.122119e-07** | **identical to every other 10-number set** |

## Verdict

**No 10-number set is more likely to hit the jackpot than any other, and no
analysis can produce one.** The selection above is optimised purely for *payout
share if it wins* — the only lever the data supports. Expected value stays
negative regardless: the measured KL8 return rate is **~57.5%** (E139), so every
100元 staked returns about 57.5元 on average, whatever the numbers.
