"""Read-only E144 re-score of the existing E135/E136 walk-forward arrays.

Predictions change at each target; this is NOT a 30-draw frozen-ticket replay.
No new models are trained. Original evaluation snapshots have been examined
in previous experiments, so this is descriptive retrospective evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("model_top10_evidence.json")
N_BOOT = 10000
BOOT_SEED = 20260910
K = 10


def bh_adjust(pvalues):
    arr = np.asarray(pvalues, dtype=float)
    order = np.argsort(arr)
    sorted_q = arr[order] * len(arr) / np.arange(1, len(arr) + 1)
    sorted_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    q = np.empty(len(arr))
    q[order] = np.minimum(sorted_q, 1.0)
    return q


def main():
    all_rows = []
    all_hits = []
    plan = None
    for experiment in ["e135_multiscale", "e136_sota2026"]:
        result_dir = ROOT / "experiments" / experiment / "results"
        current_plan = json.loads((result_dir / "plan.json").read_text())
        if plan is None:
            plan = current_plan
        else:
            for key in ["positions", "target_dates", "actuals"]:
                assert current_plan[key] == plan[key], key
        actuals = [set(a) for a in plan["actuals"]]
        for path in sorted(result_dir.glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                scores = data["probs"].astype(float)
                assert np.array_equal(data["positions"], plan["positions"])
                assert scores.shape == (len(actuals), 80)
                assert np.isfinite(scores).all()
                family = (
                    str(data["family"])
                    if "family" in data.files
                    else str(data["model"])
                )
                pools = [
                    sorted((np.lexsort((np.arange(80), -s))[:K] + 1).tolist())
                    for s in scores
                ]
                hits = np.array([len(set(p) & a) for p, a in zip(pools, actuals)])
                all_hits.append(hits)
                all_rows.append(
                    {
                        "tag": path.stem,
                        "family": family,
                        "source": str(path.relative_to(ROOT)),
                        "mean_hits": float(hits.mean()),
                        "mean_rate": float(hits.mean() / K),
                        "max_hits": int(hits.max()),
                        "counts_exact_7_8_9_10": {
                            str(n): int((hits == n).sum()) for n in range(7, 11)
                        },
                        "counts_at_least_7_8_9_10": {
                            str(n): int((hits >= n).sum()) for n in range(7, 11)
                        },
                        "hits_by_target": hits.tolist(),
                        "pools_by_target": pools,
                    }
                )
    hit_bank = np.stack(all_hits)
    n_targets = hit_bank.shape[1]
    base_pmf = hypergeom.pmf(np.arange(K + 1), 80, 20, K)
    total_pmf = np.array([1.0])
    for _ in range(n_targets):
        total_pmf = np.convolve(total_pmf, base_pmf)
    total_pmf /= total_pmf.sum()
    total_survival = np.cumsum(total_pmf[::-1])[::-1]
    indices = np.random.default_rng(BOOT_SEED).integers(
        0, n_targets, size=(N_BOOT, n_targets)
    )
    for row, hits in zip(all_rows, hit_bank):
        row["ci95_hits_draw_cluster_bootstrap"] = np.quantile(
            hits[indices].mean(axis=1), [0.025, 0.975]
        ).tolist()
        row["p_exact_one_sided_sum_hits"] = float(total_survival[int(hits.sum())])
    adjusted = bh_adjust([r["p_exact_one_sided_sum_hits"] for r in all_rows])
    for row, q in zip(all_rows, adjusted):
        row["bh_fdr_q"] = float(q)
        row["bh_fdr_pass_005"] = bool(q <= 0.05)

    family_summary = []
    for family in sorted(set(r["family"] for r in all_rows)) + ["ALL_104"]:
        mask = [
            i
            for i, row in enumerate(all_rows)
            if row["family"] == family or family == "ALL_104"
        ]
        family_hits = hit_bank[mask]
        daily_mean_hits = family_hits.mean(axis=0)
        cluster_boot = daily_mean_hits[indices].mean(axis=1)
        family_summary.append(
            {
                "family": family,
                "n_configs": len(mask),
                "n_targets": n_targets,
                "n_config_target_tickets": int(family_hits.size),
                "mean_hits_per_ticket": float(family_hits.mean()),
                "mean_rate": float(family_hits.mean() / K),
                "ci95_hits_draw_cluster_bootstrap": np.quantile(
                    cluster_boot, [0.025, 0.975]
                ).tolist(),
                "max_hits_any_ticket": int(family_hits.max()),
                "counts_exact_7_8_9_10": {
                    str(n): int((family_hits == n).sum()) for n in range(7, 11)
                },
                "counts_at_least_7_8_9_10": {
                    str(n): int((family_hits >= n).sum()) for n in range(7, 11)
                },
                "n_configs_bh_fdr_pass_005": sum(
                    all_rows[i]["bh_fdr_pass_005"] for i in mask
                ),
                "min_config_fdr_q": min(all_rows[i]["bh_fdr_q"] for i in mask),
            }
        )
    payload = {
        "scope": "Retrospective re-scoring of existing E135/E136 forecasts: daily changing top-10 tickets, not fixed tickets held for 30 draws.",
        "window": {
            "dates": [plan["target_dates"][0], plan["target_dates"][-1]],
            "n_targets": n_targets,
            "positions": plan["positions"],
        },
        "method": {
            "k": K,
            "tie_break": "lower number first",
            "ci": "10000 bootstrap replicates, target draw is cluster, all models on the same draw retained together",
            "bootstrap_seed": BOOT_SEED,
            "p_value": "exact 50-fold convolution of Hypergeometric(80,20,10), upper-tail probability of total hits under uniform independent draws",
            "fdr": "Benjamini-Hochberg across all 104 individual configurations; family averages only descriptive",
        },
        "null": {
            "mean_hits_per_ticket": 2.5,
            "p_hit_at_least": {
                str(n): float(hypergeom.sf(n - 1, 80, 20, K)) for n in range(7, 11)
            },
            "p_hit_exact": {
                str(n): float(hypergeom.pmf(n, 80, 20, K)) for n in range(7, 11)
            },
        },
        "limitations": [
            "All models share the same 50 target draws; 5200 model-target tickets are not 5200 independent draws.",
            "Window and configurations were already studied in earlier research; this new top-10 analysis is retrospective and is not a fresh untouched holdout.",
            "No significant finding proves absence of a tiny signal, and no small-sample winner establishes a persistent edge.",
            "Daily score changes make these rates inapplicable as direct estimates for tickets frozen across future 30 draws.",
        ],
        "family_summary": family_summary,
        "n_configs_fdr_pass_005": sum(row["bh_fdr_pass_005"] for row in all_rows),
        "top_configs_by_mean": [
            {
                k: v
                for k, v in r.items()
                if k not in ("pools_by_target", "hits_by_target")
            }
            for r in sorted(all_rows, key=lambda r: -r["mean_hits"])[:10]
        ],
        "configs": all_rows,
    }
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k != "configs"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
