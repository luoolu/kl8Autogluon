#!/usr/bin/env python3
"""E147: causal selectors versus equal-count random available-pool controls.

This is a retrospective, exploratory experiment, not an untouched holdout.
Run from the repository root with .venv/bin/python experiments/e147_high_hit_selector/run.py.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Tools.high_hit_research import (  # noqa: E402
    _observe,
    bh_qvalues,
    load_draws,
    load_snapshot,
    null_tail,
)

OUT = Path(__file__).resolve().parent
TARGET_DATE = "2026-09-23"
START_DATE = "2026-08-10"
SEED = 20260923
N_SIM = 5000
N_BOOT = 5000
RULES = (
    "freq40_14",
    "freq45_14",
    "shrink40_14",
    "density14",
    "yesterday_best",
    "trend7_vs_prev7",
    "freq40_plus_trend",
)
METRICS = ("density", "any40", "any45", "n40")


def rank(rule, pools, history, prior_issues):
    allowed = set(prior_issues[-14:])
    recent = set(prior_issues[-7:])
    preceding = allowed - recent
    ranked = []
    for pool in pools:
        observed = [r for r in history[pool["method"]] if r["issue"] in allowed]
        if len(observed) < 7:
            continue
        h = np.asarray([r["hits"] for r in observed])
        freq40 = float(np.mean(h >= 8))
        trend = None
        if rule in ("trend7_vs_prev7", "freq40_plus_trend"):
            current = [r["hits"] for r in observed if r["issue"] in recent]
            previous = [r["hits"] for r in observed if r["issue"] in preceding]
            if len(current) < 3 or len(previous) < 3:
                continue
            trend = (float(np.mean(current)) - float(np.mean(previous))) / 20
        if rule == "freq40_14":
            score = freq40
        elif rule == "freq45_14":
            score = float(np.mean(h >= 9))
        elif rule == "shrink40_14":
            score = (sum(h >= 8) + 14 * null_tail(8)) / (len(h) + 14)
        elif rule == "density14":
            score = float(np.mean(h)) / 20
        elif rule == "yesterday_best":
            yesterday = [r["hits"] for r in observed if r["issue"] == prior_issues[-1]]
            if not yesterday:
                continue
            score = yesterday[0] / 20
        elif rule == "trend7_vs_prev7":
            score = trend
        elif rule == "freq40_plus_trend":
            score = freq40 + trend
        else:
            raise ValueError(rule)
        ranked.append((float(score), pool))
    return sorted(ranked, key=lambda row: (-row[0], row[1]["method"]))


def random_any(n, successes, k):
    return 1.0 - math.comb(n - successes, k) / math.comb(n, k)


def point_metrics(hits):
    h = np.asarray(hits)
    return {
        "density": float(h.mean() / 20),
        "any40": float(np.any(h >= 8)),
        "any45": float(np.any(h >= 9)),
        "n40": float(np.sum(h >= 8)),
    }


def random_samples(hits, k, rng):
    """Uniform ordered indices without replacement, with bounded k=1 or 3."""
    n = len(hits)
    columns = []
    for _ in range(k):
        column = rng.integers(n, size=N_SIM)
        if columns:
            used = np.column_stack(columns)
            duplicate = np.any(column[:, None] == used, axis=1)
            while duplicate.any():
                column[duplicate] = rng.integers(n, size=int(duplicate.sum()))
                duplicate = np.any(column[:, None] == used, axis=1)
        columns.append(column)
    h = np.asarray(hits)[np.column_stack(columns)]
    return {
        "density": h.mean(axis=1) / 20,
        "any40": np.any(h >= 8, axis=1).astype(float),
        "any45": np.any(h >= 9, axis=1).astype(float),
        "n40": np.sum(h >= 8, axis=1).astype(float),
    }


def aggregate(rows, simulations, testing, seed):
    result = {}
    rng = np.random.default_rng(seed)
    for rule in RULES:
        for k in (1, 3):
            chosen = [r for r in rows if r["rule"] == rule and r["k"] == k]
            n = len(chosen)
            if not n:
                continue
            block = {"n_issues": n, "metrics": {}}
            resample = rng.integers(n, size=(N_BOOT, n)) if testing else None
            for metric in METRICS:
                selected = np.asarray([r["selected"][metric] for r in chosen])
                control = np.asarray([r["random_expectation"][metric] for r in chosen])
                difference = selected - control
                record = {
                    "selected": float(selected.mean()),
                    "matched_random": float(control.mean()),
                    "paired_excess": float(difference.mean()),
                }
                if testing:
                    boot = difference[resample].mean(axis=1)
                    record["paired_excess_ci95_by_issue"] = np.quantile(
                        boot, [0.025, 0.975]
                    ).tolist()
                    sim = (
                        sum(simulations[(r["issue"], rule, k)][metric] for r in chosen)
                        / n
                    )
                    record["matched_selection_mc_p_one_sided"] = float(
                        (1 + np.sum(sim >= selected.mean() - 1e-12)) / (N_SIM + 1)
                    )
                block["metrics"][metric] = record
            result[f"{rule}/top{k}"] = block
    return result


def main():
    all_draws = load_draws(ROOT / "Data/kl8_data.csv")
    draws = [d for d in all_draws if d["date"] < TARGET_DATE]
    start = next(i for i, d in enumerate(draws) if d["date"] >= START_DATE)
    window = draws[max(0, start - 14) :]
    history = defaultdict(list)
    prior_issues, rows, oracle, excluded, audits = [], [], [], [], []
    simulations = {}
    for draw in window:
        try:
            snapshot = load_snapshot(ROOT / "Forecasted/kl8" / draw["date"], all_draws)
            pools = snapshot["pools"]
            audits.append(snapshot["audit"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            pools = []
            excluded.append({"date": draw["date"], "reason": str(exc)})
        if draw["date"] >= START_DATE and pools:
            # Freeze all selectors before exposing this issue's outcome.
            rankings = {
                rule: rank(rule, pools, history, prior_issues) for rule in RULES
            }
            actual = set(draw["numbers"])
            all_hits = [len(set(pool["numbers"]) & actual) for pool in pools]
            oracle.append(
                {
                    "issue": draw["issue"],
                    "date": draw["date"],
                    "n_unique_pools": len(pools),
                    "n40": sum(h >= 8 for h in all_hits),
                    "n45": sum(h >= 9 for h in all_hits),
                    "best_hits": max(all_hits),
                }
            )
            for rule_index, rule in enumerate(RULES):
                ranked = rankings[rule]
                hits = [len(set(pool["numbers"]) & actual) for _, pool in ranked]
                n = len(hits)
                for k in (1, 3):
                    if n < k:
                        continue
                    n40 = sum(h >= 8 for h in hits)
                    n45 = sum(h >= 9 for h in hits)
                    controls = {
                        "density": float(np.mean(hits) / 20),
                        "any40": random_any(n, n40, k),
                        "any45": random_any(n, n45, k),
                        "n40": k * n40 / n,
                    }
                    rows.append(
                        {
                            "issue": draw["issue"],
                            "date": draw["date"],
                            "rule": rule,
                            "k": k,
                            "eligible_unique_pools": n,
                            "selected_methods": [
                                pool["method"] for _, pool in ranked[:k]
                            ],
                            "selected_hits": hits[:k],
                            "selected": point_metrics(hits[:k]),
                            "random_expectation": controls,
                        }
                    )
                    rng = np.random.default_rng(
                        np.random.SeedSequence([SEED, draw["issue"], rule_index, k])
                    )
                    simulations[(draw["issue"], rule, k)] = random_samples(hits, k, rng)
        _observe(history, pools, draw)
        prior_issues.append(draw["issue"])
    evaluated = [d for d in draws if d["date"] >= START_DATE]
    recent = {d["issue"] for d in evaluated[-21:]}
    cut = len(evaluated) // 2
    first = {d["issue"] for d in evaluated[:cut]}
    last = {d["issue"] for d in evaluated[cut:]}
    recent_rows = [r for r in rows if r["issue"] in recent]
    summaries = {
        "recent21_primary": aggregate(recent_rows, simulations, True, SEED),
        "full44_descriptive": aggregate(rows, simulations, False, SEED),
        "first_half_descriptive": aggregate(
            [r for r in rows if r["issue"] in first], simulations, False, SEED
        ),
        "second_half_descriptive": aggregate(
            [r for r in rows if r["issue"] in last], simulations, False, SEED
        ),
    }
    tests = [
        metric
        for block in summaries["recent21_primary"].values()
        for metric in block["metrics"].values()
    ]
    adjusted = bh_qvalues([r["matched_selection_mc_p_one_sided"] for r in tests])
    for record, q in zip(tests, adjusted):
        record["bh_q"] = q
    today = load_snapshot(ROOT / "Forecasted/kl8" / TARGET_DATE, all_draws)
    today_candidates = {}
    for rule in RULES:
        ranked = rank(rule, today["pools"], history, prior_issues)
        today_candidates[rule] = [
            {"score": score, **pool} for score, pool in ranked[:3]
        ]
    result = {
        "experiment": "E147",
        "target_date": TARGET_DATE,
        "target_issue": draws[-1]["issue"] + 1,
        "data_cutoff": draws[-1],
        "seed": SEED,
        "n_simulations": N_SIM,
        "n_bootstrap": N_BOOT,
        "protocol": {
            "rules": list(RULES),
            "top_k": [1, 3],
            "history_issues": 14,
            "min_observations": 7,
            "trend": "last7 mean density minus preceding7 mean density, at least3 records each",
            "composite": "equal coefficient freq40_14 + trend; no weight tuning",
            "tie_break": "lexicographic canonical method",
            "same_pool_alias_rule": "today's same-set aliases merged; canonical method history used",
            "primary_range": [evaluated[-21]["date"], evaluated[-1]["date"]],
            "full_range": [evaluated[0]["date"], evaluated[-1]["date"]],
            "control": "uniform same K distinct pools from each rule's SAME eligible issue universe",
            "control_effect": "controls for shared number preference and trying multiple available methods",
            "oracle": "all valid unique20 pools; purely retrospective best-of-many upper bound",
            "uncertainty": "paired residual bootstrap by draw issue; no pool-independent assumption",
            "p_value": "one-sided matched-pool random-selection MC; condition on realized candidate outcomes; not independent-draw permutation test",
            "bh_tests": len(tests),
            "bh_family": "7rules x2K x4metrics in recent21 split only",
            "limits": "retrospective exploratory; recent21 is NOT an untouched holdout; archive metadata cannot prove prior sealing; iid issue bootstrap does not prove temporal independence",
            "promotion": "none; require fixed future protocol and independent validation",
        },
        "oracle_summary": {
            "n_issues": len(oracle),
            "issues_with_any40": sum(r["n40"] > 0 for r in oracle),
            "issues_with_any45": sum(r["n45"] > 0 for r in oracle),
            "mean_n40": float(np.mean([r["n40"] for r in oracle])),
            "mean_n45": float(np.mean([r["n45"] for r in oracle])),
        },
        "summaries": summaries,
        "oracle_rows": oracle,
        "replay_rows": rows,
        "today_candidates": today_candidates,
        "snapshot_audits": audits,
        "excluded_snapshots": excluded,
    }
    (OUT / "e147_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    lines = [
        "# E147 — 每天都有40%+方法，能否提前选出来？",
        "",
        f"数据截止 {draws[-1]['issue']} / {draws[-1]['date']}。主比较为最近21期（{evaluated[-21]['date']} 至 {evaluated[-1]['date']}）；全44期及前后半段用于稳定性诊断。",
        "",
        "这是回顾性探索；规则因项目既有观察而选择，最近21期并非未看过的独立留出集。每期先用过去14期开奖选择，之后才评分。",
        "",
        f"44期全体合法20号池中，有40%+池的期数 **{result['oracle_summary']['issues_with_any40']}/44**，有45%+池的期数 **{result['oracle_summary']['issues_with_any45']}/44**；每天平均分别有 **{result['oracle_summary']['mean_n40']:.2f}** 和 **{result['oracle_summary']['mean_n45']:.2f}** 个。用户观察成立，但事后存在优胜池，不等于事前能准确挑到。",
        "",
        "固定七条规则：40%频率、45%频率、40%收缩频率、平均密度、昨日冠军、近7期较前7期密度变化、40%频率加趋势（系数均1、不调参）。只比较去重的20号池，至少7期历史；趋势两段分别至少3期。",
        "",
        "每期随机对照从该规则相同的可选池中均匀抽取同样1或3个不同池，精确计算随机平均密度、至少一个40%+/45%+及40%+池数的期望。这保留当天所有池的号码偏好和重叠影响，避免用‘3池最好’和‘1池随机’比较。",
        "",
        "## 最近21期主比较",
        "",
        "|规则|池数|选中密度|同池数随机密度|密度差95%区间|至少一池40%+：选择/随机|至少一池45%+：选择/随机|每期40%+池数：选择/随机|密度BH q|",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, block in summaries["recent21_primary"].items():
        rule, k = name.split("/")
        m = block["metrics"]
        d = m["density"]
        ci = d["paired_excess_ci95_by_issue"]
        lines.append(
            f"|{rule}|{k[3:]}|{d['selected']:.2%}|{d['matched_random']:.2%}|[{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}] pp|{m['any40']['selected']:.2%} / {m['any40']['matched_random']:.2%}|{m['any45']['selected']:.2%} / {m['any45']['matched_random']:.2%}|{m['n40']['selected']:.3f} / {m['n40']['matched_random']:.3f}|{d['bh_q']:.3f}|"
        )
    passing = sum(t["bh_q"] < 0.05 for t in tests)
    lines += [
        "",
        f"主比较共56项检验（7规则×2池数×4指标），BH q<0.05 的项目数为 **{passing}**。完整各指标p/q和按期开奖重采样的差值区间见JSON。对照p值来自5000次相同候选池随机选择，仅检验相对该候选集合的排序优势；不能证明彩票开奖可预测。",
        "",
        "## 稳定性：密度与40%+频率",
        "",
        "|规则/池数|前22期密度：选择/随机|后22期密度：选择/随机|44期至少一池40%+：选择/随机|",
        "|---|---:|---:|---:|",
    ]
    for name, block in summaries["full44_descriptive"].items():
        a = summaries["first_half_descriptive"][name]["metrics"]["density"]
        b = summaries["second_half_descriptive"][name]["metrics"]["density"]
        c = block["metrics"]["any40"]
        lines.append(
            f"|{name}|{a['selected']:.2%} / {a['matched_random']:.2%}|{b['selected']:.2%} / {b['matched_random']:.2%}|{c['selected']:.2%} / {c['matched_random']:.2%}|"
        )
    lines += ["", "## 今日候选（不按本次回测成绩挑冠军）", ""]
    for rule in ("shrink40_14", "freq45_14"):
        candidates = today_candidates[rule]
        lines += [f"### {rule}", ""]
        for p in candidates:
            numbers = " ".join(f"{n:02}" for n in p["numbers"])
            lines.append(f"- {p['method']}: `{numbers}`")
        intersection = set.intersection(*(set(p["numbers"]) for p in candidates))
        lines += [
            "",
            "三池严格交集：`"
            + " ".join(f"{n:02}" for n in sorted(intersection))
            + "`。",
            "",
        ]
    lines += [
        "## 结论与下一步",
        "",
        "每天有高命中池的观察，适合转化为固定数量的事前选池任务。先锁定规则和号码、记录每期真实命中，再比较相同可选池与相同组数随机对照。本实验未据回顾性冠军晋升策略；交集表示号码重叠，不能当成额外中奖概率。新数据的前瞻记录应保留首次预测版本，修改另留版本。",
        "",
        "可复现命令：`.venv/bin/python experiments/e147_high_hit_selector/run.py`。",
    ]
    (OUT / "E147_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "oracle": result["oracle_summary"],
                "n_bh_significant": passing,
                "primary": summaries["recent21_primary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
