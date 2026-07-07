# Release Notes — v4.53.0 (E117 draw-order deep-dive + E118 multi-lottery transfer + pick-k full-hit planner)

**Release date**: 2026-07-07

## Summary

Three user asks on 2026-07-07: (1) study the **ball draw order** (出球顺序) history on 17500.cn plus other methods from across the web, pushing density toward extreme hit rates ("pick-10 hit-10"); (2) does **fine-tuning AutoGluon with multi-lottery data** (SSQ, DLT, QXC, …, all available on 17500.cn) help? — crawl and test; (3) **model post-processing** — pick-5/6/7/8/9/10 full-hit plans and high-density plans, referencing the latest time-series methods.

1. **E117 — draw order carries zero exploitable signal (research).** Full 1998-draw draw-order history crawled from the Tuganjue API behind 17500.cn (cross-validated 99.85% against local data; 3 source typos dropped). Six hypothesis families (position uniformity, number-position bias, order-bucket → next-day hit rate, position transition, curve shape, folk claims) plus an ML last line of defense (9 order-derived features, logistic, walk-forward, 590 test days: **AUC 0.4994, top-20 hit 25.18%**) — all null. The only marginal candidate (pos-1 first ball re-appearing next day at 27.08%) dies under Bonferroni (p_adj=0.204) and collapses to 23.3% in 2026. The 20th independent i.i.d. Bernoulli(0.25) confirmation, on a brand-new dimension.
2. **E118 — multi-lottery transfer does not help (research).** Crawled qlc (2,956), qxc (3,360), pl3/pl5 (7,652 each) from `data.17500.cn/{name}_asc.txt`; combined with local ssq/dlt. Controlled A/B (same models DirectTabular+RecursiveTabular, same budget/seed, 40-day rolling no-leakage eval): KL8-only 25.63% vs KL8+6-lotteries 26.63%, paired **p = 0.426** — noise. Physical draw machines share only randomness; there is no transferable structure. The 21st i.i.d. confirmation. Not wired into production training.
3. **`Tools/pick_k_planner.py` (production).** Daily `PICK_K_PLANNER.md` for k = 5…10: per-k single-ticket recommendation (all-method vote top-k, drop-yesterday — same source as the confidence core), the exact full-hit odds `C(20,k)/C(80,k)` (pick-5 1/1,551 … pick-10 1/8.91M), and the **wheel-pool cost-probability table** — the only honest lever: buying all `C(m,k)` tickets of an m-number pool converts P(Hypergeom(80,20,m) ≥ k) into a guaranteed full hit (e.g. pick-5, m=10, ¥504 → 6.47%). 175-day no-leakage backtest shows observed hit histograms match theory (0 full hits ≈ expectation). Wired into `run_daily.py` (kl8 only).
4. **Latest TS methods check** (per the user's paperswithcode pointer): TimesFM-2.5 / Chronos-2 / Moirai-2.0 / TiRex / TimeGPT-2 reviewed — Chronos-2 already in production; Moirai-2/Sundial falsified in E115; the rest are the same "learn shared temporal structure" paradigm, which cannot apply to structureless Bernoulli noise. Quarterly re-check via the E115 harness stays the policy.

> **Honest scope**: per-number KL8 draws remain i.i.d. Bernoulli(0.25) (confirmed 21×, now including draw order and cross-lottery transfer). "Pick-10 hit-10" has a fixed single-ticket probability of ~1/8.91M regardless of method; the only honest lever is combinatorial wheeling (buying probability with money at constant EV). KL8 long-run return ≈ 71%; any implied EV > 71% is wrong.

## 1. E117 — draw order (17500.cn / Tuganjue)

`experiments/e117_draw_order/`:

- `fetch_draw_order.py`: full-history crawler for `https://tb.tuganjue.com/api/kl8/getTbList?action=cqzs` (needs `Referer`; `cqzs.winnum` is the true ball order, `*` markers stripped) → `draw_order.csv` (1998 draws, 2020001–2026177).
- `analyze_order.py` (H1–H6): position uniformity 0/20 significant; number-position bias 0/80; order buckets (first-5 / last-5 / pos-1 / pos-20) → next-day hit-rate CIs all cover 25%; point-biserial r = −0.00006; curve-shape features 0/4; folk claims all consistent with randomness.
- `pos1_deep_dive.py`: exact binomial p=0.034 → Bonferroni×6 p_adj=0.204; permutation p=0.015 but year-by-year unstable (2026: 23.3%); even if real, pick-10-hit-10 gain is ×1.08 (negligible).
- `ml_order_features.py`: 9 features → logistic walk-forward 70/30: AUC 0.4994, top-20 hit rate 25.18% (p=0.62).
- `E117_FINDINGS.md`: conclusions + the machine-fairness-audit framing (the crawler's only long-term value).

## 2. E118 — multi-lottery transfer

`experiments/e118_multi_lottery/`:

- `fetch_multi_lottery.py`: qlc/qxc/pl3/pl5 from the open `data.17500.cn/*_asc.txt` endpoints.
- `transfer_test.py`: A (80 KL8 0/1 series) vs B (193 series incl. qlc 30, ssq-red 33, dlt-front 35, pl3/pl5/qxc digit series), identical budget/seed; 40-day rolling no-leakage eval → A 25.63% ± 8.56%, B 26.63% ± 9.01%, paired t = 0.805, p = 0.426.
- `E118_FINDINGS.md`: full write-up incl. the latest-TS-methods survey table.

## 3. pick-k planner (production)

`Tools/pick_k_planner.py` → `Forecasted/kl8/<date>/PICK_K_PLANNER.md` + `pick_k_planner.json`:

- Per k ∈ {5..10}: single-ticket pick (vote top-k, drop-yesterday), exact full-hit odds and prize, wheel-pool table (m = k … k+8: tickets, cost, P(full hit) with 1/n), and the 175-day no-leakage hit histogram vs theory.
- Honest disclaimer built in: singles are ordering/pool-trimming aids (25% per number, ex ante); the wheel table is the only honest probability-for-money exchange; EV stays ~71%.
- Wired into `Tools/run_daily.py` after the confidence core.

## 4. Tests

- `tests/test_e117_draw_order.py` (9): data integrity vs local CSV, hypergeometric next-day overlap, first-5-bucket ≈ 25%, position zero-correlation, 1.12e-7 math, honest findings doc.
- `tests/test_pick_k_planner.py` (9): hypergeometric pmf normalization, pool-probability monotonicity, m=k degeneracy to single-ticket odds, full-pool certainty, top-k exclusion/determinism, honest rendering.
- Full suite: **576 passed, 2 skipped**.

## 5. Version

- `pyproject.toml` 4.52.0 → **4.53.0**; `CHANGELOG.md` updated; memory (E117/E118) appended.
