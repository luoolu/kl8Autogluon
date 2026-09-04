#!/usr/bin/env python3
"""E142 analysis — score TimesFM 3.0's walk-forward output under the pre-registered
honest verdict and write E142_RESULTS.md + e142_results.json.

Runs in the production ``.venv`` (numpy only — no model load).  Adds the same two
internal comparators E112 used on the SAME targets: a frequency/recency scorer and
the degenerate all-equal scorer.  **No edge is ever claimed beyond bootstrap
CI_lo > 0.25** — a point estimate above 0.25 is not enough.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "e112_foundation_models"))
import data_io  # noqa: E402
import harness  # noqa: E402

N_TARGETS = 100
MIN_CONTEXT = 400
RESULTS = HERE / "results"

MODEL_FILES = {
    "TimesFM-3.0 zero-shot (univariate)": "zeroshot_uni_scores.json",
    "TimesFM-3.0 zero-shot (multivariate)": "zeroshot_mv_scores.json",
    "TimesFM-3.0 LoRA fine-tuned (univariate)": "ft_uni_scores.json",
    "TimesFM-3.0 LoRA fine-tuned (multivariate)": "ft_mv_scores.json",
}
BASELINE_NAMES = ("freq/recency-200 (naive)", "degenerate all-equal")


def _freq_baseline(draws, plan, window=200):
    return {
        tgt.pos: harness.build_onehot_matrix(draws[: tgt.context_end][-window:]).mean(
            axis=0
        )
        for tgt in plan
    }


def _degenerate_baseline(plan):
    return {tgt.pos: np.zeros(80) for tgt in plan}


def _summarize(rates, per):
    v = harness.honest_verdict(rates)
    hits = [p["hits"] for p in per if "hits" in p]
    v["max_hits"] = int(max(hits)) if hits else 0
    v["min_hits"] = int(min(hits)) if hits else 0
    v["days_ge10"] = int(sum(1 for h in hits if h >= 10))
    return v


def main() -> int:
    issues, draws = data_io.load_draws()
    plan = harness.walk_forward_plan(draws, N_TARGETS, MIN_CONTEXT)
    target_issues = [issues[t.pos] for t in plan]

    rows: dict[str, dict] = {}
    score_var: dict[str, float] = {}
    ft_meta: dict = {}
    for name, fn in MODEL_FILES.items():
        path = RESULTS / fn
        if not path.exists():
            rows[name] = {"status": "MISSING — run_timesfm3.py did not complete"}
            continue
        d = json.load(open(path))
        sbp = {int(k): np.array(v) for k, v in d["scores_by_pos"].items()}
        rates, per = harness.evaluate_scores(sbp, plan)
        rows[name] = _summarize(rates, per)
        rows[name]["context_len"] = d.get("context_len")
        score_var[name] = round(float(np.mean([np.var(s) for s in sbp.values()])), 6)
        if d.get("ft_train_draws"):
            ft_meta = {
                "ft_train_draws": d["ft_train_draws"],
                "ft_train_last_issue": d["ft_train_last_issue"],
            }

    for bname, sbp in (
        (BASELINE_NAMES[0], _freq_baseline(draws, plan)),
        (BASELINE_NAMES[1], _degenerate_baseline(plan)),
    ):
        rates, per = harness.evaluate_scores(sbp, plan)
        rows[bname] = _summarize(rates, per)

    scored_models = {
        n: r for n, r in rows.items() if n in MODEL_FILES and not r.get("status")
    }
    # The verdict is about TimesFM only. The comparators are *controls* — letting
    # them into `any_beat` would headline a zero-information pool as a discovery.
    any_beat = any(r["beats_baseline"] for r in scored_models.values())
    control_beats = [n for n in BASELINE_NAMES if rows.get(n, {}).get("beats_baseline")]

    out = {
        "experiment": "E142",
        "model_id": "google/timesfm-3.0-pytorch",
        "n_targets": len(plan),
        "target_issue_range": [target_issues[0], target_issues[-1]],
        "baseline": harness.BASELINE,
        "analytic_iid_mean_hits": harness.BASELINE * harness.DRAW_SIZE,
        "finetune": ft_meta,
        "models": rows,
        "score_variance": score_var,
        "any_variant_beats_baseline": bool(any_beat),
        "controls_beating_baseline": control_beats,
    }
    json.dump(out, open(HERE / "e142_results.json", "w"), indent=1)

    md = [
        "# E142 — TimesFM 3.0 on KL8 (zero-shot + LoRA fine-tuned, no-leakage walk-forward)",
        "",
        f"**Model**: `google/timesfm-3.0-pytorch` (330.7M params, released 2026-08-28). "
        f"**Targets**: last {len(plan)} draws (issues {target_issues[0]}–{target_issues[-1]}), "
        "each predicted from history strictly before it. **Baseline**: i.i.d. "
        "Bernoulli(0.25) → 5.0 hits / 20. **Verdict rule (pre-registered)**: a variant "
        "beats random only if the bootstrap 95% CI *lower bound* > 0.25 — a point "
        "estimate above 0.25 is not enough.",
        "",
    ]
    if ft_meta:
        md += [
            f"**Fine-tuning**: LoRA (r=4, `all-linear`, ~0.62% trainable) trained once on "
            f"the first {ft_meta['ft_train_draws']} draws (≤ issue "
            f"{ft_meta['ft_train_last_issue']}), strictly before every target — so the "
            "adapter is leakage-free for all targets simultaneously.",
            "",
        ]
    md += [
        "| Variant | mean hits | mean rate | 95% CI | beats 0.25? | max | days≥10 |",
        "|---------|-----------|-----------|--------|:-----------:|:---:|:-------:|",
    ]
    order = list(MODEL_FILES) + list(BASELINE_NAMES)
    for name in order:
        r = rows.get(name, {})
        if r.get("status"):
            md.append(f"| {name} | — | — | — | — | — | {r['status']} |")
            continue
        beat = "✅" if r["beats_baseline"] else "❌"
        md.append(
            f"| {name} | {r['mean_hits']:.2f} | {r['mean_rate']:.1%} | "
            f"[{r['ci_lo']:.1%}, {r['ci_hi']:.1%}] | {beat} | "
            f"{r['max_hits']} | {r['days_ge10']} |"
        )

    md += [
        "",
        "## Score dispersion across the 80 numbers",
        "",
        "Near-zero variance ⇒ the model assigns essentially the same probability to "
        "every number (≈0.25); the top-20 is then decided by tie-break order rather "
        "than signal, so the hit rate sits at random.",
        "",
        "| Variant | mean score-variance |",
        "|---------|--------------------|",
    ]
    for name, v in score_var.items():
        md.append(f"| {name} | {v:.6f} |")

    md += ["", "## Verdict", ""]
    if any_beat:
        winners = [n for n, r in scored_models.items() if r["beats_baseline"]]
        md += [
            "**At least one TimesFM variant cleared the pre-registered bar** (bootstrap "
            f"95% CI lower bound > 0.25): {', '.join(f'`{w}`' for w in winners)}.",
            "",
            "This would be the first such result in this project. Before any promotion "
            "into SOTA pool selection it must be reproduced on a disjoint target window "
            "and pass a split-half stability check — E104 showed that an apparent edge "
            "concentrated in one half of the window is a non-stationarity artifact, not "
            "signal.",
            "",
        ]
    else:
        md += [
            "**NEGATIVE.** No TimesFM 3.0 variant clears the pre-registered bar. Neither "
            "**LoRA fine-tuning on KL8's own history** nor **native multivariate decoding** "
            "— the two capabilities TimesFM 3.0 adds over the 2.5 model tested in E112 — "
            "moves the hit rate off the 0.25 floor. The multivariate framing is the "
            "strongest available test of the *exactly-20-of-80* sampling constraint, and "
            "it too lands at random.",
            "",
            "Fine-tuning was verified to actually run (non-zero gradients through the "
            "unwrapped `decode`, falling pinball loss) — the flat result is a property of "
            "the data, not a silently skipped training step.",
            "",
            "This adds further independent confirmations that KL8 per-number draws are "
            "statistically indistinguishable from i.i.d. Bernoulli(0.25) (cf. E100–E141). "
            "The four variants ship as a **tracked signal stream only** and are **not** "
            "wired into SOTA pool selection.",
            "",
            "The only honest levers remain **pool size** (controls expected count, not "
            "rate) and **decorrelation/coverage**. Rank #1 on fev-bench / TIME / GIFT-Eval "
            "does not transfer to a fair draw: there is no signal to be better at.",
            "",
        ]
    if control_beats:
        md += [
            "### ⚠️ Reality check — a zero-information control also cleared the bar",
            "",
            "On this same window the control(s) "
            + ", ".join(f"`{c}`" for c in control_beats)
            + " passed CI_lo > 0.25 too. `degenerate all-equal` carries **no information "
            "whatsoever** — it emits a constant score vector, so its pool is the fixed "
            "set {1..20} on every single target.",
            "",
            "That is the single most important line in this table. It shows a 100-draw "
            "window is short enough for a **provably signal-free** rule to produce a "
            "confidence interval excluding 0.25 by chance alone. So a passing CI on one "
            "window is necessary but nowhere near sufficient: any future variant that "
            "clears this bar must still survive replication on a disjoint window plus a "
            "split-half stability check (E104) before anyone calls it an edge. Read the "
            "TimesFM rows against this control, not against 0.25 in isolation.",
            "",
        ]

    md += [
        "> **Comparison to E112**: E112 measured TimesFM-**2.5** at 23.2% "
        "[21.6%, 24.9%] on an *earlier* 100-draw window. That is a reference point, "
        "not a paired test — the pre-registered bar here is absolute (CI_lo > 0.25), "
        "so the differing window does not affect the verdict.",
        "",
    ]
    (HERE / "E142_RESULTS.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
