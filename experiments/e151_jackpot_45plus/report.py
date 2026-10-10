"""E151 report renderer: results/e151_results.json -> E151_RESULTS.md.

Pure formatting; every headline sentence is computed from the JSON. Judgements
follow PREREGISTRATION.md §F, fixed before the data were seen: a "significant"
result needs BH q<0.05, the same direction in both halves and a win over the
zero-information controls; anything else is NEGATIVE.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e149_pwc_sota.metrics import bh_qvalues  # noqa: E402

RESULTS = HERE / "results" / "e151_results.json"
OUT = HERE / "E151_RESULTS.md"
ALPHA = 0.05
METRICS = ("mean_hits", "any45", "any40")
LITERATURE = [
    ("Toto 2.0", "2026-05-19", "已测 E141（AG_Toto2 生产中）", "NEGATIVE"),
    ("Chronos-2", "2025-10-17", "已测 E141 + 本次 单变量/80 变量联合/LoRA", "见下表"),
    ("Moirai 2.0", "2025-11-12", "已测 E115", "NEGATIVE"),
    ("TiRex-2", "2026-07-01", "本次新跑（原生多变量 + 单变量）", "见下表"),
    ("TinyCast", "2026-08-16", "本次新跑", "见下表"),
    ("NanoForecast v0.5", "2026-09-15", "本次新跑（500k 权重，上下文 256）", "见下表"),
    ("Timer-S1", "2026-03-05", "无公开代码/权重，跳过", "—"),
    ("TIDES", "2026-10-05", "无公开代码，跳过", "—"),
    ("SEER", "2026-10-02", "检索+事件推理，无代码，跳过", "—"),
    ("TimeBraid", "2026-09-24", "时序+语言，无代码，跳过", "—"),
    ("Recursive Flow Matching", "2026-05-26", "无时序预测代码，跳过", "—"),
    (
        "Forecast Collapse in TSFMs",
        "2026-08-14",
        "分析论文；与 E103 坍缩结论一致",
        "引用",
    ),
    ("TimesFM 2.5 / 3.0", "—", "已测 E112 / E142（生产中）", "NEGATIVE"),
    ("TiRex", "2025-05", "已测 E112；本次同窗口对照", "见下表"),
    ("Sundial", "—", "已测 E115", "NEGATIVE"),
    ("fev-bench / It's TIME / AIRS-Bench", "—", "基准，不适用", "—"),
    ("TimeSeriesScientist / Intern-S2", "—", "agent 类，不适用", "—"),
    ("cine MRI / NOAH / Cadence", "—", "领域专用，不适用", "—"),
]
# Figures from the first (pre-review) run, kept so the effect of each fix is visible.
PRE_REVIEW = {
    "primary_p": 0.274,
    "primary_obs": 5.049,
    "fm_min_q": 0.916,
    "fm_best_top20": ("chronos2_uni", 5.027),
    "median_scored": (
        "chronos2_uni",
        "chronos2_multi",
        "chronos2_cross",
        "chronos2_lora_multi",
        "tirex1_uni",
    ),
}


def f(x, nd=3, pct=False):
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return f"{x:,}"
    if pct:
        return f"{100 * float(x):.{nd}f}%"
    return f"{float(x):.{nd}f}"


def one_in(p):
    return "—" if not p else f"1/{round(1 / p):,}"


def stat_cells(s, nd=3, pct=False):
    if not s:
        return "— | — | — | —"
    return (
        f"{f(s.get('observed'), nd, pct)} | {f(s.get('null_mean'), nd, pct)} ± "
        f"{f(s.get('null_sd'), nd, pct)} | {f(s.get('p_upper'), 3)} | {f(s.get('p_lower'), 3)}"
    )


def verdict(q, first, second, obs, reference, expected):
    """§F: BH q<0.05, both halves above `expected`, and `obs` above the best control."""
    if q is None or q >= ALPHA:
        return "NEGATIVE（BH q≥0.05）"
    if first is None or second is None or not (first > expected and second > expected):
        return "NEGATIVE（分段方向不一致）"
    if obs is None or reference is None or obs <= reference:
        return "NEGATIVE（未胜零信息对照）"
    return "通过三条判定"


def fm_rows(fm):
    return {n: r for n, r in (fm or {}).items() if not n.startswith("_")}


def best_control(fm, key):
    rows = fm_rows(fm)
    controls = {n: r for n, r in rows.items() if n.startswith("control_")}
    if not controls:
        return None, None
    name = max(controls, key=lambda n: controls[n][key])
    return name, controls[name][key]


def fm_verdicts(fm):
    """§F applied to every BH-tested model, for top-20 and top-10."""
    rows = fm_rows(fm)
    tested = fm["_family"]["tested"] if fm else []
    out = {}
    for n in tested:
        r = rows[n]
        res = {}
        for k in (20, 10):
            _, ref = best_control(fm, f"top{k}_mean_hits")
            res[k] = verdict(
                r.get(f"top{k}_q"),
                r.get(f"top{k}_first_half"),
                r.get(f"top{k}_second_half"),
                r.get(f"top{k}_mean_hits"),
                ref,
                r.get(f"top{k}_expected"),
            )
        out[n] = res
    return out


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def section_verdict(res: dict, lines: list):
    a = res["archive"]
    fm = res.get("fm")
    b1 = [v for v in a["b1_method_statistics"].values() if isinstance(v, dict)]
    b2 = a["b2_selection_grid"]
    primary = next(r for r in b2["rules"] if r["is_primary"])
    secondary = [
        (r, m)
        for r in b2["rules"]
        for m in METRICS
        if not (r["is_primary"] and m == "mean_hits")
    ]
    qs = bh_qvalues([r[m]["p_upper"] for r, m in secondary])
    b4 = a["b4_consensus"]
    b3 = a["b3_hindsight"]["pick10_jackpot_bound_per_draw"]
    lines += ["## 0. 结论速读", ""]
    lines.append(
        f"- **45%+ 方法**：B1 五项统计 p（≥实际）最小 {f(min(v['p_upper'] for v in b1))}、"
        f"p（≤实际）最小 {f(min(v['p_lower'] for v in b1))}（§3）；主检验 p = {f(primary['mean_hits']['p_upper'])}"
        f"（{f(primary['mean_hits']['observed'])} vs 零假设 {f(primary['mean_hits']['null_mean'])}）；"
        f"{len(qs)} 项次要检验 BH q<0.05 的有 **{int(sum(q < ALPHA for q in qs))}** 项（最小 q {f(min(qs))}）。"
    )
    lines.append(
        f"- **45%+ 共识选十**（§6）：{b4['n_days']} 期平均 {f(b4['consensus']['10']['mean_hits'])}（期望 2.5）"
        f" vs 恒推 1..10 {f(b4['fixed_1_to_k']['10']['mean_hits'])} vs 随机 10 {f(b4['random_k']['10']['mean_hits'])}；"
        f"选 10/9/8/7 全中各 {', '.join(str(b4['consensus'][k]['full_hits']) for k in ('10', '9', '8', '7'))} 次。"
    )
    lines.append(
        f"- **后见之明参考值**（§5）：就算每天提前知道哪个池命中最高，再从它里面均匀抽 10 号，"
        f"头奖也只有 {one_in(b3['observed'])}/期（零假设 {one_in(b3['null_mean'])}，p = {f(b3['p_upper'])}）。"
    )
    if fm:
        tested = fm["_family"]["tested"]
        rows = fm_rows(fm)
        verdicts = fm_verdicts(fm)
        n_pass = sum(
            v[20].startswith("通过") or v[10].startswith("通过")
            for v in verdicts.values()
        )
        best20 = max(tested, key=lambda n: rows[n]["top20_mean_hits"])
        c20, v20 = best_control(fm, "top20_mean_hits")
        best10 = max(tested, key=lambda n: rows[n]["top10_mean_hits"])
        c10, v10 = best_control(fm, "top10_mean_hits")
        n_brier = sum(rows[n]["brier_vs_constant_pct"] > 0 for n in tested)
        n_brier_rc = sum(rows[n]["brier_recentred_vs_constant_pct"] > 0 for n in tested)
        lines.append(
            f"- **榜单新模型**（§7）：{len(tested)} 个模型、{fm['_family']['n_tests']} 项命中检验一族，最小 BH q = {f(fm['_family']['min_q'])}，"
            f"通过 §F 三条判定的 **{n_pass}** 个；top-20 最好 `{best20}` {f(rows[best20]['top20_mean_hits'])} vs 零信息对照最好 `{c20}` {f(v20)}；"
            f"top-10 最好 `{best10}` {f(rows[best10]['top10_mean_hits'])} vs `{c10}` {f(v10)}；"
            f"Brier 优于常数的 {n_brier} 个（去水平后 {n_brier_rc} 个）。"
        )
    else:
        lines.append("- **榜单新模型**：结果缺失。")
    audit = res["audit"]
    parts = []
    for name in ("E143", "E144", "E145", "E150"):
        r = audit.get(name)
        if r:
            parts.append(
                f"{name} {r['n_settled']}/{r['horizon']} 期、全中 {sum(r['full_hits'])} 次"
            )
    e143c = audit.get("E143", {}).get("verified_custody")
    lines.append(
        "- **事后审计**（§8）："
        + "；".join(parts)
        + (
            f"；E143 托管可证窗口（2026237 起 {e143c['n_settled']} 期）平均 {f(e143c['mean_hits'][0])}/2.5"
            if e143c
            else ""
        )
        + f"；{audit['_family']['n_tests']} 项选十均值检验最小 BH q = {f(audit['_family']['min_q'])}。"
    )
    t = res.get("tickets")
    if t:
        o10 = t["exact_odds"]["10"]
        lines.append(
            f"- **交付**（§9）：8 组互不重号选十 + 内嵌选九/八/七，SHA-256 `{t['sha256'][:12]}…`；"
            f"30 期任一注中 10 的精确概率 {f(o10['any_ticket_in_horizon'], 5, True)}（1/{o10['any_ticket_in_horizon_one_in']:,}），与选什么号无关。"
        )
    else:
        lines.append("- **交付**：票未生成（见 §9）。")
    lines.append("")


def section_archive(a: dict, lines: list):
    lines += [
        "## 1. 档案与门控",
        "",
        f"- 期间 {a['first_day']} → {a['last_day']} 共 {a['draws_first_to_last_gated']} 个真实开奖期，严格门控通过 **{a['n_days']} 期**；"
        f"查询范围内 {a['draws_in_range']} 期开奖中 {a['n_missing_snapshot']} 期没有快照（含 04-13→05-19 的连续空洞），"
        f"其余排除原因：{a['excluded_reasons']}。",
        f"- 方法名（含别名）{a['n_methods']} 个；开奖替换零假设 N = {a['n_null']}。",
        f"- 固定单池精确尾概率：≥8 {f(a['exact_tails']['p40_single_pool'], 4, True)}、"
        f"≥9 {f(a['exact_tails']['p45_single_pool'], 4, True)}、≥10 {f(a['exact_tails']['p50_single_pool'], 4, True)}。",
        "",
    ]


def section_yesterday(y: dict, lines: list):
    lines += [
        f"## 2. A. 昨日 {y['date']}（第 {y['issue']} 期）全表",
        "",
        f"{y['n_distinct_pools']} 个不同 20 号池（只计通过共享校验的严格 20 号池，DensityOptimizer 等变长池不计，"
        "故少于 YESTERDAY_HITS 的全口径 414）。",
        "",
        "| 阈值 | 实际池数 | 线性期望 | 零假设均值 | 零假设分位 | p（≥实际） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for thr, row in y["thresholds"].items():
        lines.append(
            f"| ≥{thr}/20 | {row['observed_pools']} | {f(row['linear_expectation'], 1)} | "
            f"{f(row['null_mean'], 1)} | {f(row['null_percentile'], 3)} | {f(row['p_upper'], 3)} |"
        )
    lines += ["", "45%+ 的池：", ""]
    for p in y["pools_ge45"]:
        alias = (
            "" if len(p["aliases"]) == 1 else f"（别名 {', '.join(p['aliases'][1:])}）"
        )
        lines.append(
            f"- `{p['method']}`{alias} {p['hits']}/20：{' '.join(f'{n:02d}' for n in p['hit_numbers'])}"
        )
    lines.append("")


def section_b1(
    b1: dict, lines: list, title="## 3. B1. 45%+ 方法统计 vs 开奖替换零假设"
):
    lines += [
        title,
        "",
        f"{b1['n_days']} 期 × {b1['n_methods']} 方法。",
        "",
        "| 统计量 | 实际 | 零假设均值 ± sd | p（≥实际） | p（≤实际） | n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "daily_pools_ge45": "日均 ≥9 中的不同池数",
        "max_method_45_count": "单方法 45%+ 累计次数最大值",
        "dispersion_45_counts": "方法 45%+ 次数 var/mean（n = 方法数）",
        "next_draw_after_45": "45%+ 次日该方法平均命中（期望 5；n = 事件数）",
        "repeat_45_within_7_draws": "45%+ 后 7 期内再 45%+ 的比例（n = 事件数）",
    }
    for key, label in names.items():
        s = b1.get(key)
        if not s:
            continue
        n = s.get("n_events", s.get("n_methods", "—"))
        lines.append(f"| {label} | {stat_cells(s)} | {n} |")
    lines.append("")


def section_b2(b2: dict, lines: list):
    rules = b2["rules"]
    primary = next(r for r in rules if r["is_primary"])
    secondary = [
        (r, m)
        for r in rules
        for m in METRICS
        if not (r["is_primary"] and m == "mean_hits")
    ]
    qs = bh_qvalues([r[m]["p_upper"] for r, m in secondary])
    qmap = {(id(r), m): q for (r, m), q in zip(secondary, qs)}
    s = primary["mean_hits"]
    lines += [
        "## 4. B2. 事前选池网格（27 规则 × 3 指标）",
        "",
        "每期只用更早开奖期内的档案；按方法排名取当日前 K 个**不同**池，用当日开奖评分。"
        "零假设：同一批池只换开奖；对照：同日同 K 个随机不同池的精确期望（实际开奖）。",
        "",
        f"**主检验（预先指定）** 评分 {primary['scoring']}、窗口 {primary['window']} 期、K={primary['k']}、指标=平均命中："
        f"实际 {f(s['observed'])} vs 零假设 {f(s['null_mean'])} ± {f(s['null_sd'])}，p = {f(s['p_upper'])}；"
        f"同日随机 K 池 {f(s['same_day_random_k'])}；前半 {f(s['first_half'])} / 后半 {f(s['second_half'])}"
        f"（零假设 {f(s['null_first_half'])} / {f(s['null_second_half'])}）。"
        f" 判定：**{verdict(s['p_upper'], s['first_half'], s['second_half'], s['observed'], s['same_day_random_k'], 5.0)}**（主检验按未校正 p 判）。",
        "",
        "| 评分 | W | K | 期数 | 均池数 | 平均命中 实际/零假设/同日随机 | p | q | any45 实际/零假设/同日随机 | p | q | any40 实际/零假设/同日随机 | p | q |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|",
    ]
    for r in rules:
        cells = [r["scoring"], r["window"], r["k"], r["n_days"], f(r["mean_pools"], 2)]
        for m in METRICS:
            s = r[m]
            q = qmap.get((id(r), m))
            cells += [
                f"{f(s['observed'], 3)} / {f(s['null_mean'], 3)} / {f(s['same_day_random_k'], 3)}",
                f(s["p_upper"]),
                "主" if q is None else f(q),
            ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    n_sig = int(sum(q < ALPHA for q in qs))
    lines += [
        "",
        f"次要检验 {len(qs)} 项（含主规则的 any45/any40），BH q<0.05：**{n_sig}** 项；最小 q = {f(min(qs))}。",
        "",
    ]


def section_b3(b3: dict, lines: list, title="## 5. B3. 后见之明参考值"):
    b = b3["pick10_jackpot_bound_per_draw"]
    lines += [
        title,
        "",
        "一个假想的预言家：每天提前知道哪个池命中最高（现实中不可能），再从该池内均匀抽 10 号。"
        "这是该预言家的精确命中率，不是所有预言家的上界（若还知道池内哪些号会开，会更高）。",
        "",
        "| 统计量 | 实际 | 零假设均值 ± sd | p（≥实际） | p（≤实际） |",
        "|---|---:|---:|---:|---:|",
        f"| 当日最佳池命中（/20） | {stat_cells(b3['best_pool_mean'])} |",
        f"| 有 ≥10 中池的日比例 | {stat_cells(b3['days_with_a_50pct_pool'], 3, True)} |",
        f"| 预言家选 10 单期 P(10/10) | {stat_cells(b, 3, True)} |",
        "",
        f"最佳池命中分布：{b3['best_pool_hits_distribution']}。参考值 = {one_in(b['observed'])}/期（零假设 {one_in(b['null_mean'])}），"
        f"无条件 = 1/{b3['unconditional_one_in']:,}。即使这一步能做到，头奖概率也只从 1/8.9M 升到 ≈{one_in(b['observed'])}。",
        "",
    ]


def _pick_rows(block: dict, label: str):
    rows = []
    for k, s in block.items():
        rows.append(
            f"| {label} | {k} | {s['n_days']} | {f(s['mean_hits'])} | {f(s['expected_mean'], 2)} | "
            f"{f(s['exact_p_mean'])} | {s['max_hits']} | {s['full_hits']} | {f(s['expected_full_hits'], 4)} | "
            f"{f(s['first_half_mean'])} / {f(s['second_half_mean'])} |"
        )
    return rows


def section_b4(b4: dict, lines: list, title="## 6. B4. 45%+ 共识选 k"):
    lines += [
        title,
        "",
        f"每期取此前 {b4['window']} 期内 45%+ 次数最高的 {b4['top_methods']} 个方法（同池只投一票），投票取 top-k；{b4['n_days']} 期。",
        "",
        "| 方案 | k | 期数 | 平均命中 | 期望 | 精确 p | 最高 | k/k 全中 | 全中期望 | 前半/后半 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines += _pick_rows(b4["consensus"], "45+ 共识")
    lines += _pick_rows(b4["fixed_1_to_k"], "恒推 1..k")
    lines += _pick_rows(b4["random_k"], "随机 k")
    lines += [
        "",
        f"最近一期入选方法：{', '.join(f'`{m}`' for m in (b4.get('last_day_methods') or []))}。",
        "",
    ]


def section_sensitivity(a: dict, sens: dict, lines: list):
    lines += [
        f"## 6b. 敏感性：{sens['first_day']} 起（E140/E141 修复后）{sens['n_days']} 期",
        "",
    ]
    section_b1(sens["b1_method_statistics"], lines, title="### B1（子集）")
    section_b3(sens["b3_hindsight"], lines, title="### B3（子集）")
    section_b4(sens["b4_consensus"], lines, title="### B4（子集）")
    full = a["b1_method_statistics"]["next_draw_after_45"]
    sub = sens["b1_method_statistics"]["next_draw_after_45"]
    n_full, n_sub = full.get("n_events") or 0, sub.get("n_events") or 0
    if n_full > n_sub > 0:
        pre = (full["observed"] * n_full - sub["observed"] * n_sub) / (n_full - n_sub)
        same = (pre > 5.0) == (sub["observed"] > 5.0)
        lines += [
            "45%+ 次日该方法平均命中（期望 5）："
            f"子集 {f(sub['observed'])}（{n_sub} 事件，未校正 p = {f(sub['p_upper'])}；子集 5 项按 BH 上界 q ≈ {f(min(1.0, sub['p_upper'] * 5))}），"
            f"修复前的互补部分 {f(pre)}（{n_full - n_sub} 事件），全样本 {f(full['observed'])}（p = {f(full['p_upper'])}）。"
            f"两段方向{'一致' if same else '相反'}，按 §F 判 **{'需复核' if same and sub['p_upper'] * 5 < ALPHA else 'NEGATIVE'}**。"
            "事件按期聚类（同一期所有 45%+ 方法共享下一期开奖），有效样本远小于事件数，零假设已按期模拟。",
            "",
        ]


def section_fm(fm: dict | None, lines: list):
    lines += ["## 7. C. 榜单新模型（150 期滚动，无泄漏）", ""]
    lines += [
        "| 论文（paperswithcode 2026-10-10 顺序节选） | 发表 | 处理 | 结论 |",
        "|---|---|---|---|",
    ]
    for paper, date, action, status in LITERATURE:
        lines.append(f"| {paper} | {date} | {action} | {status} |")
    lines.append("")
    if not fm:
        lines += ["（模型结果缺失）", ""]
        return
    rows = fm_rows(fm)
    verdicts = fm_verdicts(fm)
    lines += [
        "分数 = 9 分位均值（Chronos-2/TiRex/TiRex-2/TinyCast 无均值头，库里叫 mean 的输出其实是中位数；NanoForecast 用其点预测头，训练损失 0.5·MSE+0.5·MAE）。"
        "“分数和/期”应接近 20（0.25×80）；“Brier 去水平”把每期分数平移到均值 0.25 后再算，只看排序信息。",
        "",
        "| 模型 | 上下文 | 分数和/期 | top-20 均命中（期望 5） | p | q | top-10 均命中（期望 2.5） | p | q | Brier 原始 | Brier 去水平 | λ 去水平 | 换手 Jaccard | top-20 前/后半 | top-10 最高 | §F |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for name, r in rows.items():
        ctx = r.get("meta", {}).get("context_limit", "—")
        tag = ""
        if r.get("identical_to"):
            tag = f"（≡ {r['identical_to']}，不入 BH）"
        elif r.get("identical_ranking_to"):
            tag = f"（排序 ≡ {r['identical_ranking_to']}）"
        v = verdicts.get(name)
        vtxt = (
            "—"
            if not v
            else (
                "通过"
                if (v[20].startswith("通过") or v[10].startswith("通过"))
                else "NEGATIVE"
            )
        )
        lines.append(
            f"| `{name}`{tag} | {ctx} | {f(r['score_sum_per_draw'], 1)} | {f(r['top20_mean_hits'])} | {f(r['top20_p'])} | {f(r.get('top20_q'))} | "
            f"{f(r['top10_mean_hits'])} | {f(r['top10_p'])} | {f(r.get('top10_q'))} | {f(r['brier_vs_constant_pct'], 2)}% | "
            f"{f(r['brier_recentred_vs_constant_pct'], 2)}% | {f(r['shrink_lambda_recentred_median'], 2)} | {f(r['pool_churn_jaccard'], 2)} | "
            f"{f(r['top20_first_half'], 2)} / {f(r['top20_second_half'], 2)} | {r['top10_max_hits']} | {vtxt} |"
        )
    tested = fm["_family"]["tested"]
    distinct = {
        n: r
        for n, r in rows.items()
        if not r.get("identical_to") and not r.get("identical_ranking_to")
    }
    n_targets = next(iter(distinct.values()))["n_targets"]
    p8, p9 = float(hypergeom.sf(7, 80, 20, 10)), float(hypergeom.sf(8, 80, 20, 10))
    high8 = [
        f"`{n}` {r['top10_max_hits']}/10"
        for n, r in distinct.items()
        if r["top10_max_hits"] >= 8
    ]
    n9 = sum(r["top10_max_hits"] >= 9 for r in distinct.values())
    c20, v20 = best_control(fm, "top20_mean_hits")
    c10, v10 = best_control(fm, "top10_mean_hits")
    n_pass = sum(
        v[20].startswith("通过") or v[10].startswith("通过") for v in verdicts.values()
    )
    lines += [
        "",
        f"{len(tested)} 个模型 × 2 指标 = {fm['_family']['n_tests']} 项一族 BH：最小 q = {f(fm['_family']['min_q'])}，q<0.05 **{int(sum(min(rows[n]['top20_q'], rows[n]['top10_q']) < ALPHA for n in tested))}** 项；"
        f"通过 §F 三条判定（q<0.05 + 前后半均高于期望 + 胜过零信息对照最好值 top-20 `{c20}` {f(v20)} / top-10 `{c10}` {f(v10)}）的模型 **{n_pass}** 个。"
        f" Brier 原始优于常数 {sum(rows[n]['brier_vs_constant_pct'] > 0 for n in tested)} 个，去水平后 {sum(rows[n]['brier_recentred_vs_constant_pct'] > 0 for n in tested)} 个；"
        f"去水平 λ 中位全为 {sorted({f(rows[n]['shrink_lambda_recentred_median'], 2) for n in tested})}。",
        "",
        f"选十视角：全表 {len(distinct)} 条不同序列 × {n_targets} 期中，top-10 出现 ≥8/10 共 {len(high8)} 次"
        f"（精确期望 {len(distinct) * n_targets * p8:.2f}）：{'、'.join(high8) if high8 else '无'}；≥9/10 共 {n9} 次（期望 {len(distinct) * n_targets * p9:.3f}）。"
        "大表里偶发的高命中正是“系统找到了”这类标题的来源，与信息量无关。",
        "",
    ]
    if fm["_family"]["missing_preregistered"]:
        lines += [f"⚠️ 预注册模型缺失：{fm['_family']['missing_preregistered']}。", ""]


def _audit_table(r: dict, lines: list, with_q: bool):
    size = r["ticket_sizes"][0]
    lines += [
        "| 票 | 号码 | 平均命中 | 期望 | 最高 | ≥7 | ≥8 | ≥9 | 全中 | 精确 p（均值） | BH q |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, t in enumerate(r["tickets"]):
        p = None if r["mean_hits_p"] is None else r["mean_hits_p"][i]
        q = (r.get("mean_hits_q") or [None] * len(r["tickets"]))[i] if with_q else None
        lines.append(
            f"| {i + 1} | {' '.join(f'{n:02d}' for n in t)} | {f(r['mean_hits'][i])} | {f(r['expected_mean'][i], 2)} | "
            f"{r['max_hits'][i]} | {r['hits_ge']['7'][i]} | {r['hits_ge']['8'][i]} | {r['hits_ge']['9'][i]} | {r['full_hits'][i]} | {f(p)} | {f(q)} |"
        )
    extra = []
    if r.get("best_per_draw_mean") is not None:
        extra.append(
            f"每期最佳票平均 {f(r['best_per_draw_mean'])}（同票组随机开奖 {f(r.get('best_per_draw_null_mean'))}）"
        )
    if r.get("note"):
        extra.append(r["note"])
    lines += ["", "；".join(extra), ""]
    _ = size


def section_audit(d: dict, lines: list):
    lines += [
        "## 8. D. 事后审计（冻结票的前向成绩）",
        "",
        f"E144/E145/E150 均在首期开奖前提交；E143 的提交晚于其首期开奖（见注），故另列托管可证窗口。{d['_family']['n_tests']} 项选十均值检验一族 BH，最小 q = {f(d['_family']['min_q'])}。",
        "",
    ]
    for name in ("E143", "E144", "E145", "E150"):
        r = d.get(name)
        if not r:
            continue
        size = r["ticket_sizes"][0]
        lines += [
            f"### {name}（自 {r['first_issue']} 期起，{size} 号 × {len(r['tickets'])} 张，已开 {r['n_settled']}/{r['horizon']} 期）",
            "",
        ]
        if r.get("custody_note"):
            lines += [f"注：{r['custody_note']}。预注册的 30 期窗口：", ""]
        _audit_table(r, lines, with_q=not r.get("verified_custody") and name != "E150")
        if r.get("verified_custody"):
            vc = r["verified_custody"]
            vc["tickets"] = r["tickets"]
            lines += [
                f"托管可证窗口（{vc['first_issue']} 起，已开 {vc['n_settled']}/{vc['horizon']} 期，入 BH 族）：",
                "",
            ]
            _audit_table(vc, lines, with_q=True)
        lines += [
            f"逐期（{name}）："
            + "，".join(
                f"{iss}:{'/'.join(map(str, h))}"
                for iss, h in zip(r["issues"], r["per_draw_hits"])
            ),
            "",
        ]


def section_tickets(t: dict | None, lines: list):
    lines += ["## 9. E. 交付：未来 30 期（第 2026269–2026298 期）8 组互不重号选十", ""]
    if not t:
        lines += ["（未生成）", ""]
        return
    lines += [
        f"数据截止第 {t['cutoff_issue']} 期；偏好流 {len(t['streams'])} 条：{', '.join(t['streams'])}（FM 流只用入 BH 的 {len(t['fm_models_in_stream'])} 个模型）；"
        f"阵营：{'; '.join('+'.join(c) for c in t['camps'])}。种子 {t['seed']}，{t['generated_at'][:16]} 生成一次；票面 SHA-256 `{t['sha256'][:16]}…`（`tickets_frozen.json`）。",
        "",
        "| 组 | 阵营 | 选十 | 内嵌选九 | 内嵌选八 | 内嵌选七 | 最长连号 | ≤31 | 和 |",
        "|---:|---|---|---|---|---|---:|---:|---:|",
    ]
    for r in t["tickets"]:
        lines.append(
            f"| {r['group']} | {r['camp']} | **{r['pick10']}** | {r['pick9']} | {r['pick8']} | {r['pick7']} | "
            f"{r['max_consecutive_run']} | {r['n_le_31']} | {r['sum']} |"
        )
    lines += [
        "",
        "| 玩法 | 单注单期全中 | 8 注任一单期 | 30 期至少一次 | 全中奖金 | 30 期成本 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, o in t["exact_odds"].items():
        lines.append(
            f"| 选{k} 全中 | 1/{o['single_ticket_one_in']:,} | {f(o['any_ticket_per_draw'], 4, True)} | "
            f"{f(o['any_ticket_in_horizon'], 4, True)}（1/{o['any_ticket_in_horizon_one_in']:,}） | {o['full_hit_prize']:,} 元 | {o['cost_in_horizon']} 元 |"
        )
    c = t["construction"]
    runs = c["max_runs_after"]
    lines += [
        "",
        f"构造：Hungarian 偏好值 {f(c['preference_value_before'], 3)} → 连号修复后 {f(c['preference_value_after'], 3)}"
        f"（允许损失 {f(c['preference_value_tolerance'], 3)}），连号惩罚 {c['crowding_penalty_before']} → {c['crowding_penalty_after']}，"
        f"{c['crowding_repair_moves']} 次交换，各组最长连号 {runs}"
        + (
            "。"
            if max(runs) <= 2
            else f"；**有 {sum(x > 2 for x in runs)} 组仍含 ≥3 连号**：2% 偏好值下限优先于连号目标。"
        ),
        "",
        "**票面声明**：8 组平铺 01–80，每期总命中恒为 20、每组平均恒为 2.5（恒等式）；每注选十 P(10/10) = 1/8,911,711，与任何其他 10 号组合完全相同；"
        "分数只决定号码分到哪一组，不改变任何号码被开出的概率；选十名义返奖率 56.98%，期望恒为负。",
        "",
    ]


def _best_tested(fm, rows):
    if not fm:
        return "—"
    name = max(fm["_family"]["tested"], key=lambda n: rows[n]["top20_mean_hits"])
    return f"`{name}` {f(rows[name]['top20_mean_hits'])}"


def section_errata(res: dict, lines: list):
    fm = res.get("fm") or {}
    rows = fm_rows(fm)
    a = res["archive"]
    primary = next(r for r in a["b2_selection_grid"]["rules"] if r["is_primary"])
    lines += ["## 10. 勘误与过程记录（§F 要求）", ""]
    lines += [
        "**预注册文本勘误**：",
        "- §0 选九全中 1/1,380,687 是截断值，精确为 C(20,9)/C(80,9) = 17/23,471,690 = 1/1,380,687.6（四舍五入 1,380,688）。",
        f"- §A 的“414 个不同 20 号池”是全口径（含变长池）；严格 20 号池为 {a['yesterday']['n_distinct_pools']} 个，线性期望相应为 "
        f"{f(a['yesterday']['thresholds']['8']['linear_expectation'], 1)} / {f(a['yesterday']['thresholds']['9']['linear_expectation'], 1)} / {f(a['yesterday']['thresholds']['10']['linear_expectation'], 1)}。",
        "- §C NanoForecast 上下文写 ≤512，实际 500k 权重固定 256；Chronos-2 上限 8192，本次为可比统一截断 2048。",
        "- 敏感性子集起点 2026-08-10 对应 E140 期号序位修复 + E141 AutoGluon 1.6 升级（同日 2026-08-09），代码注释原误写为仅 E141。",
        "- 代码中设定但预注册未列的参数：收缩先验强度 14；窗口内资格 = 至少一半档案日；方法离散度 min_obs 30（子集 15）；"
        "LoRA 300 步、lr 1e-5、64 窗 × 512、步长 8、batch 8；额外加入 `tirex2_uni`（预注册只列多变量）。",
        "",
        "**运行后修复（均非按结果方向选择；修复前后数字并列）**：",
        f"- 独立复核发现 Chronos-2 与 TiRex 库里名为 mean 的输出是中位数，{len(PRE_REVIEW['median_scored'])} 个配置原按中位数评分（每期分数和 0.2–1.1），"
        f"违反预注册“9 分位均值”；已改为 9 分位均值并重跑，旧文件移至 `results/superseded_median/`。"
        f"修复前 FM 最小 q {PRE_REVIEW['fm_min_q']}、top-20 最好 `{PRE_REVIEW['fm_best_top20'][0]}` {PRE_REVIEW['fm_best_top20'][1]}；修复后最小 q {f(fm.get('_family', {}).get('min_q'))}、"
        f"top-20 最好 {_best_tested(fm, rows)}。",
        f"- B2 的 K 原按方法名计数（别名并列），改为当日前 K 个不同池，并补上预注册的同日随机 K 池对照。主检验 p：{PRE_REVIEW['primary_p']}（{PRE_REVIEW['primary_obs']}）→ "
        f"{f(primary['mean_hits']['p_upper'])}（{f(primary['mean_hits']['observed'])}）。",
        "- Brier/λ 增加去水平版本（原始版主要反映概率水平而非排序信息）。",
        "- E143 票的 git 提交（d3ca596，2026-09-04 09:05）晚于首期开奖，审计另列 2026237 起的托管可证窗口；审计 13 项 p 值加 BH。",
        "- FM 偏好流改为只用入 BH 的模型（原含 `chronos2_cross` 重复计权）；`tickets.csv` 存在时拒绝覆盖，票面 SHA 写入 `tickets_frozen.json`。",
        "- 档案覆盖改为按全部开奖期清点（原只数有文件夹的日子）；窗口改用开奖序位而非期号原值。",
        "- 首次结果（13:26）之后、复核之前对 `fm_analyze.py`（13:31，排除重复计算）与 `report.py`（13:48，加列）的两次编辑未改变任何判定。",
        "",
    ]
    cross = rows.get("chronos2_cross", {})
    if cross.get("identical_to"):
        lines.append(
            f"- `chronos2_cross`（80 条单变量任务 + cross_learning）与 `{cross['identical_to']}` 逐位相同（最大差 {cross.get('max_abs_diff_vs_twin', 0):.1e}），是同一计算，只保留一个入 BH。"
        )
    lines += [
        "- 2026-01-01–2026-03-17 的 55 份快照 `daily_report.json` 缺失且文件时间为 2026-05-29（回填），按门控排除。",
        "",
    ]


def main():
    res = json.loads(RESULTS.read_text())
    a = res["archive"]
    lines = [
        f"# E151 — 45%+ 方法深度研究 + 榜单新模型 + 未来 30 期 8 组选十（{res['generated_at'][:10]}）",
        "",
        f"数据截止第 {res['data_last_issue']} 期；目标第 {res['target_issues'][0]}–{res['target_issues'][1]} 期。"
        " 预注册：`PREREGISTRATION.md`（推送 GitHub 后运行）。复现：`.venv/bin/python experiments/e151_jackpot_45plus/fm_runner.py`，"
        "然后 `run.py`，再 `report.py`。",
        "",
    ]
    section_verdict(res, lines)
    section_archive(a, lines)
    section_yesterday(a["yesterday"], lines)
    section_b1(a["b1_method_statistics"], lines)
    section_b2(a["b2_selection_grid"], lines)
    section_b3(a["b3_hindsight"], lines)
    section_b4(a["b4_consensus"], lines)
    if a.get("sensitivity_post_fix"):
        section_sensitivity(a, a["sensitivity_post_fix"], lines)
    section_fm(res.get("fm"), lines)
    section_audit(res["audit"], lines)
    section_tickets(res.get("tickets"), lines)
    section_errata(res, lines)
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
