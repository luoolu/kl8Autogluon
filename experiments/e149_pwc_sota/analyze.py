#!/usr/bin/env python3
"""E149 analysis, frozen before the full run (see PREREGISTRATION.md).

Entries = each successful model + four ensembles. Controls (fixed ticket,
constant 0.25, hot-30 frequency, previous draw, seeded random) share the exact
same targets but are not part of the multiple-comparison family.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.e149_pwc_sota import metrics as m  # noqa: E402
from experiments.e149_pwc_sota.run import (  # noqa: E402
    DATA,
    MODELS,
    MULTIVARIATE,
    binary_matrix,
)
from Tools.high_hit_research import load_draws  # noqa: E402

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
SEED = 20260925
ALPHA = 0.05
P40 = 0.0708858523665


def load_models():
    loaded, failed = {}, {}
    for name in MODELS:
        path = RESULTS / f"{name}.npz"
        if path.exists():
            with np.load(path) as data:
                loaded[name] = {key: data[key] for key in data.files}
        else:
            error = RESULTS / f"{name}.error.txt"
            failed[name] = error.read_text().strip() if error.exists() else "missing"
    return loaded, failed


def controls(y_all, ordinals, issues):
    fixed = np.full((len(ordinals), 80), m.BASE_RATE)
    hot = np.stack([y_all[t - 30 : t].mean(axis=0) for t in ordinals])
    echo = np.stack([y_all[t - 1] for t in ordinals]).astype(float)
    rand = np.stack([np.random.default_rng([SEED, int(i)]).random(80) for i in issues])
    return {
        "control_fixed_1_20": (fixed, fixed),
        "control_hot30": (hot, hot),
        "control_previous_draw": (echo, None),
        "control_random": (rand, None),
    }


def evaluate(scores, probs, y, draws_n):
    h = m.hits(scores, y)
    half = len(h) // 2
    out = {
        "mean_hits": float(h.mean()),
        "hits_ci95": m.bootstrap_ci(h),
        "p_hits": m.mean_hits_pvalue(h.mean(), len(h)),
        "first_half_mean": float(h[:half].mean()),
        "second_half_mean": float(h[half:].mean()),
        "n_ge8": int((h >= 8).sum()),
        "n_ge9": int((h >= 9).sum()),
        "expected_ge8": P40 * len(h),
        **m.diagnostics(scores),
    }
    if probs is not None:
        b = m.brier(probs, y)
        diff = b - 0.1875
        out.update(
            {
                "brier": float(b.mean()),
                "brier_skill": float(1 - b.mean() / 0.1875),
                "brier_diff_ci95": m.bootstrap_ci(diff),
                "p_brier_better": float(ttest_1samp(diff, 0, alternative="less").pvalue)
                if diff.std() > 0
                else 1.0,
                "logloss": float(m.logloss(probs, y).mean()),
                "mean_prob": float(np.clip(probs, 0, 1).mean()),
            }
        )
    return out


def main():
    loaded, failed = load_models()
    if not loaded:
        raise SystemExit("no model results")
    first = next(iter(loaded.values()))
    ordinals, issues, y = first["target_ordinals"], first["target_issues"], first["y"]
    for name, data in loaded.items():
        if not (
            np.array_equal(data["target_ordinals"], ordinals)
            and np.array_equal(data["y"], y)
        ):
            raise ValueError(f"{name}: targets differ")
    draws = load_draws(DATA)
    y_all = binary_matrix(draws)
    if not np.array_equal(y_all[ordinals], y):
        raise ValueError("stored outcomes differ from data")

    probs = {name: np.clip(d["preds"], 0, 1) for name, d in loaded.items()}
    multi = [n for n in loaded if n in MULTIVARIATE]
    prob_mean = np.mean(list(probs.values()), axis=0)
    shrunk, lambdas = m.walk_forward_shrink(prob_mean, y, min_history=10)
    entries = {name: (d["preds"], probs[name]) for name, d in loaded.items()}
    entries.update(
        {
            "ens_rank_mean_all": (
                m.rank_mean([d["preds"] for d in loaded.values()]),
                None,
            ),
            "ens_rank_mean_multivariate": (
                m.rank_mean([loaded[n]["preds"] for n in multi]),
                None,
            ),
            "ens_prob_mean_all": (prob_mean, prob_mean),
            "ens_shrink_to_base_rate": (shrunk, shrunk),
        }
    )
    rows = {name: evaluate(s, p, y, len(y)) for name, (s, p) in entries.items()}
    control_rows = {
        name: evaluate(s, p, y, len(y))
        for name, (s, p) in controls(y_all, ordinals, issues).items()
    }
    names = list(rows)
    for key, qkey in (("p_hits", "q_hits"), ("p_brier_better", "q_brier")):
        family = [n for n in names if key in rows[n]]
        for n, q in zip(family, m.bh_qvalues([rows[n][key] for n in family])):
            rows[n][qkey] = q
    fixed_mean = control_rows["control_fixed_1_20"]["mean_hits"]
    for n in names:
        r = rows[n]
        r["promote_hits"] = bool(
            r["q_hits"] < ALPHA
            and r["mean_hits"] > fixed_mean
            and r["first_half_mean"] > 5
            and r["second_half_mean"] > 5
        )
        r["improves_probabilistic_quality"] = bool(
            "q_brier" in r
            and r["q_brier"] < ALPHA
            and r["logloss"] < 0.5623351446188083
        )
    result = {
        "n_targets": int(len(y)),
        "target_issues": [int(issues[0]), int(issues[-1])],
        "models_ok": list(loaded),
        "models_failed": failed,
        "seconds": {
            n: json.loads((RESULTS / f"{n}.json").read_text())["seconds"]
            for n in loaded
        },
        "entries": rows,
        "controls": control_rows,
        "shrink_lambda_mean_after_warmup": float(np.nanmean(lambdas)),
        "shrink_lambda_last": float(lambdas[-1]),
        "promoted": [n for n in names if rows[n]["promote_hits"]],
        "quality_improvers": [
            n for n in names if rows[n]["improves_probabilistic_quality"]
        ],
    }
    (EXP / "e149_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("n_targets", "promoted", "quality_improvers", "models_failed")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
