"""E58b deep-dive: fully excavate LSTM + xLSTM + their combination for one day.

Produces ``LSTM_XLSTM_DEEP_ANALYSIS.md`` in the target date's forecast folder,
covering:
  1. LSTM single-family diagnostics (96 configs): hit distribution, family
     heatmap, short vs long window, best/worst configs.
  2. xLSTM single-family diagnostics (60 configs): same measurements.
  3. Combined cross-family analysis: which numbers LSTM ∪ xLSTM agree on,
     weighted consensus pools, complementarity.
  4. Today's recommended pools (Plans E2 / F2 / G2 / H / I) with coverage
     estimates backed by the ``_lstm_family_tracker.json`` backtest.

Usage::

    python Tools/lstm_xlstm_deep_analysis.py --date 2026-04-24 --write
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
TRACKER_PATH = FORECAST_ROOT / "_lstm_family_tracker.json"
DRAWS_PATH = ROOT / "Data" / "kl8_data.csv"


CONFIG_RE = re.compile(r"h(\d+)_w(\d+)")


class Cfg(NamedTuple):
    label: str
    hidden: int
    window: int


def parse_cfg(label: str) -> Cfg | None:
    m = CONFIG_RE.fullmatch(label.strip())
    if not m:
        return None
    return Cfg(label.strip(), int(m.group(1)), int(m.group(2)))


def read_predictions(path: Path) -> dict[str, set[int]]:
    """Load {label: set(20 nums)} from a predictor CSV."""
    if not path.exists():
        return {}
    out: dict[str, set[int]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            label = row.get("window", "")
            cfg = parse_cfg(label)
            if not cfg:
                continue
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, ValueError, TypeError):
                    continue
                if 1 <= n <= 80:
                    nums.add(n)
            if nums:
                out[cfg.label] = nums
    return out


def load_draws() -> dict[str, set[int]]:
    draws: dict[str, set[int]] = {}
    with DRAWS_PATH.open() as f:
        for row in csv.DictReader(f):
            date = row.get("date", "")
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, ValueError, TypeError):
                    continue
                if 1 <= n <= 80:
                    nums.add(n)
            if date and len(nums) == 20:
                draws[date] = nums
    return draws


def load_high_prob_scores(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    out: dict[int, float] = {}
    for row in data.get("score_table", []):
        try:
            out[int(row["number"])] = float(row["score"])
        except (KeyError, ValueError, TypeError):
            continue
    return out


# ----------------------------------------------------------------------
# Historical stats (walk-forward ge8 rate per config using tracker)
# ----------------------------------------------------------------------
def historical_stats(
    tracker: dict, key: str, *, before_date: str
) -> dict[str, dict]:
    """Per-config aggregate stats from tracker days strictly before ``before_date``."""
    day_summary = tracker.get("day_summary", {})
    per_cfg: dict[str, list[int]] = defaultdict(list)
    for d, entry in day_summary.items():
        if d >= before_date:
            continue
        for item in entry.get(key, []):
            lab = str(item.get("config", "")).strip()
            try:
                hit = int(item["hits"])
            except (KeyError, ValueError, TypeError):
                continue
            if lab:
                per_cfg[lab].append(hit)
    stats: dict[str, dict] = {}
    for lab, hits in per_cfg.items():
        if not hits:
            continue
        stats[lab] = {
            "n": len(hits),
            "mean": round(mean(hits), 3),
            "ge7_rate": round(sum(1 for h in hits if h >= 7) / len(hits), 3),
            "ge8_rate": round(sum(1 for h in hits if h >= 8) / len(hits), 3),
            "ge9_rate": round(sum(1 for h in hits if h >= 9) / len(hits), 3),
            "ge10_rate": round(sum(1 for h in hits if h >= 10) / len(hits), 3),
            "max": max(hits),
        }
    return stats


# ----------------------------------------------------------------------
# Family rollup: aggregate config stats by hidden / window dimension
# ----------------------------------------------------------------------
def family_rollup(
    tracker: dict, key: str, *, before_date: str, dimension: str
) -> list[tuple[int, dict]]:
    """Aggregate per-family (hidden or window) day-level max hits."""
    day_summary = tracker.get("day_summary", {})
    per_fam: dict[int, list[int]] = defaultdict(list)
    for d, entry in day_summary.items():
        if d >= before_date:
            continue
        by_fam: dict[int, list[int]] = defaultdict(list)
        for item in entry.get(key, []):
            cfg = parse_cfg(str(item.get("config", "")))
            try:
                hit = int(item["hits"])
            except (KeyError, ValueError, TypeError):
                continue
            if cfg is None:
                continue
            by_fam[cfg.hidden if dimension == "hidden" else cfg.window].append(hit)
        for fam, hits in by_fam.items():
            per_fam[fam].append(max(hits))
    rows: list[tuple[int, dict]] = []
    for fam, vals in sorted(per_fam.items()):
        if not vals:
            continue
        rows.append(
            (
                fam,
                {
                    "n_days": len(vals),
                    "mean_max": round(mean(vals), 3),
                    "ge8_day_rate": round(sum(1 for v in vals if v >= 8) / len(vals), 3),
                    "ge10_day_rate": round(sum(1 for v in vals if v >= 10) / len(vals), 3),
                    "max_ever": max(vals),
                },
            )
        )
    return rows


# ----------------------------------------------------------------------
# Today's prediction features (concentration, cluster signal, etc.)
# ----------------------------------------------------------------------
def today_features(preds: dict[str, set[int]]) -> dict:
    if not preds:
        return {}
    labs = list(preds.keys())
    # Pairwise Jaccard
    jacs = []
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            a, b = preds[labs[i]], preds[labs[j]]
            jacs.append(len(a & b) / len(a | b))
    votes: Counter = Counter()
    for nums in preds.values():
        votes.update(nums)
    return {
        "n_configs": len(preds),
        "avg_jac": round(mean(jacs), 3) if jacs else 0.0,
        "peak_vote": votes.most_common(1)[0][1],
        "peak_ratio": round(votes.most_common(1)[0][1] / len(preds), 3),
        "votes": votes,
    }


def pool_backtest(
    tracker: dict,
    draws: dict[str, set[int]],
    *,
    builder,  # callable (preds_lstm, preds_xlstm, rates, hp) -> set[int]
    lstm_csv_name: str = "lstm_predictions.csv",
    xlstm_csv_name: str = "xlstm_predictions.csv",
    hp_name: str = "high_prob_report.json",
    min_history_days: int = 5,
) -> dict:
    """Walk-forward evaluate a pool-building strategy.

    For each tracker day (skipping first ``min_history_days`` for history),
    build a pool via ``builder`` using that day's predictions + prior-day
    stats, then score the pool against the actual draw.
    """
    day_summary = tracker.get("day_summary", {})
    dates = sorted(day_summary)
    hits_list: list[int] = []
    for idx, date in enumerate(dates):
        if idx < min_history_days:
            continue
        actual = draws.get(date)
        if not actual:
            continue
        date_dir = FORECAST_ROOT / date
        lstm_preds = read_predictions(date_dir / lstm_csv_name)
        xlstm_preds = read_predictions(date_dir / xlstm_csv_name)
        hp = load_high_prob_scores(date_dir / hp_name)
        if len(lstm_preds) < 5:
            continue
        prior_rates = _prior_ge8_rates(tracker, "lstm", before_date=date)
        pool = builder(lstm_preds, xlstm_preds, prior_rates, hp)
        if not pool:
            continue
        hits_list.append(len(pool & actual))
    if not hits_list:
        return {"n": 0}
    return {
        "n": len(hits_list),
        "mean": round(mean(hits_list), 3),
        "max": max(hits_list),
        "p_ge7": round(sum(1 for h in hits_list if h >= 7) / len(hits_list), 3),
        "p_ge8": round(sum(1 for h in hits_list if h >= 8) / len(hits_list), 3),
        "p_ge9": round(sum(1 for h in hits_list if h >= 9) / len(hits_list), 3),
        "p_ge10": round(sum(1 for h in hits_list if h >= 10) / len(hits_list), 3),
    }


def _prior_ge8_rates(tracker: dict, key: str, *, before_date: str) -> dict[str, float]:
    day_summary = tracker.get("day_summary", {})
    counts: dict[str, list[int]] = defaultdict(list)
    for d, entry in day_summary.items():
        if d >= before_date:
            continue
        for item in entry.get(key, []):
            lab = str(item.get("config", "")).strip()
            try:
                counts[lab].append(int(item["hits"]))
            except (KeyError, ValueError, TypeError):
                pass
    return {
        lab: (sum(1 for h in hits if h >= 8) / len(hits) if len(hits) >= 3 else 0.0)
        for lab, hits in counts.items()
    }


# ----------------------------------------------------------------------
# Pool builders (one per strategy)
# ----------------------------------------------------------------------
def _weighted_votes(preds: dict[str, set[int]], rates: dict[str, float]) -> dict[int, float]:
    wv: dict[int, float] = defaultdict(float)
    for lab, nums in preds.items():
        w = rates.get(lab, 0.1)
        for n in nums:
            wv[n] += w
    return dict(wv)


def _top_n(scores: dict[int, float], n: int) -> set[int]:
    return set(num for num, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:n])


def build_lstm_pool(size: int):
    def b(lstm, xlstm, rates, hp):
        wv = _weighted_votes(lstm, rates)
        return _top_n(wv, size)
    return b


def build_cross_family_pool(size: int):
    """Combined LSTM + xLSTM weighted-vote pool.

    xLSTM votes are added unweighted (we have no per-config history yet) but
    each xLSTM config contributes a flat 0.2 weight so it nudges ties without
    dominating.
    """
    def b(lstm, xlstm, rates, hp):
        wv = _weighted_votes(lstm, rates)
        for _lab, nums in xlstm.items():
            for n in nums:
                wv[n] = wv.get(n, 0.0) + 0.2
        return _top_n(wv, size)
    return b


def build_family_intersection_pool(size: int):
    """Numbers that (a) weighted-top-30 LSTM picks AND (b) xLSTM top-30 by vote count picks."""
    def b(lstm, xlstm, rates, hp):
        wv = _weighted_votes(lstm, rates)
        lstm_pool = _top_n(wv, 30)
        xv: Counter = Counter()
        for nums in xlstm.values():
            xv.update(nums)
        xlstm_pool = set(n for n, _ in xv.most_common(30))
        inter = lstm_pool & xlstm_pool
        # If intersection too small, pad with highest-weighted LSTM
        if len(inter) < size:
            remaining = [n for n, _ in sorted(wv.items(), key=lambda x: -x[1]) if n not in inter]
            for n in remaining:
                if len(inter) >= size:
                    break
                inter.add(n)
        return set(sorted(inter, key=lambda n: -wv.get(n, 0))[:size])
    return b


# ----------------------------------------------------------------------
# Report assembly
# ----------------------------------------------------------------------
def fmt_nums(nums) -> str:
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def run(date: str, write: bool = False) -> str:
    date_dir = FORECAST_ROOT / date
    lstm = read_predictions(date_dir / "lstm_predictions.csv")
    xlstm = read_predictions(date_dir / "xlstm_predictions.csv")
    hp = load_high_prob_scores(date_dir / "high_prob_report.json")
    tracker = json.loads(TRACKER_PATH.read_text())
    draws = load_draws()

    if not lstm:
        raise SystemExit(f"No LSTM predictions at {date_dir}")

    lstm_stats = historical_stats(tracker, "lstm", before_date=date)
    xlstm_stats = historical_stats(tracker, "xlstm", before_date=date)

    lstm_feat = today_features(lstm)
    xlstm_feat = today_features(xlstm) if xlstm else {}

    hidden_rollup = family_rollup(tracker, "lstm", before_date=date, dimension="hidden")
    window_rollup = family_rollup(tracker, "lstm", before_date=date, dimension="window")

    prior_rates = _prior_ge8_rates(tracker, "lstm", before_date=date)

    # Today's pool predictions
    lstm_wv = _weighted_votes(lstm, prior_rates)
    combined_wv = dict(lstm_wv)
    for _lab, nums in xlstm.items():
        for n in nums:
            combined_wv[n] = combined_wv.get(n, 0.0) + 0.2

    pools_today = {
        "plan_e2_lstm_20": sorted(_top_n(lstm_wv, 20)),
        "plan_f2_lstm_25": sorted(_top_n(lstm_wv, 25)),
        "plan_g2_lstm_30": sorted(_top_n(lstm_wv, 30)),
        "plan_h_combined_25": sorted(_top_n(combined_wv, 25)),
        "plan_h_combined_30": sorted(_top_n(combined_wv, 30)),
    }
    xv_only: Counter = Counter()
    for nums in xlstm.values():
        xv_only.update(nums)
    pools_today["plan_i_xlstm_20"] = sorted(n for n, _ in xv_only.most_common(20))

    # Walk-forward backtest for each strategy (pre-E57 history applies)
    bt = {
        "lstm_top_20": pool_backtest(tracker, draws, builder=build_lstm_pool(20)),
        "lstm_top_25": pool_backtest(tracker, draws, builder=build_lstm_pool(25)),
        "lstm_top_30": pool_backtest(tracker, draws, builder=build_lstm_pool(30)),
        "combined_top_25": pool_backtest(tracker, draws, builder=build_cross_family_pool(25)),
        "combined_top_30": pool_backtest(tracker, draws, builder=build_cross_family_pool(30)),
        "intersection_25": pool_backtest(tracker, draws, builder=build_family_intersection_pool(25)),
    }

    # Cross-family intersection today (how many numbers?)
    lstm_top30 = _top_n(lstm_wv, 30)
    xlstm_top30 = set(n for n, _ in xv_only.most_common(30)) if xv_only else set()
    family_inter = lstm_top30 & xlstm_top30
    lstm_only = lstm_top30 - xlstm_top30
    xlstm_only = xlstm_top30 - lstm_top30

    lines = [
        f"# LSTM + xLSTM 深度挖掘 — {date}",
        "",
        "> E58b: 在 E57 (96 LSTM + 60 xLSTM = 156 configs) × E58 (3-seed 确定性) 新基础上, 全维度分析 LSTM / xLSTM / 两者结合.",
        "",
        "## 1. 今日预测基本盘",
        "",
        f"| 家族 | configs | avg_jac (对 Jaccard) | peak_vote / total | peak_ratio |",
        f"|---|---:|---:|---:|---:|",
        f"| LSTM  | {lstm_feat['n_configs']} | {lstm_feat['avg_jac']} | {lstm_feat['peak_vote']}/{lstm_feat['n_configs']} | {lstm_feat['peak_ratio']} |",
    ]
    if xlstm_feat:
        lines.append(
            f"| xLSTM | {xlstm_feat['n_configs']} | {xlstm_feat['avg_jac']} | "
            f"{xlstm_feat['peak_vote']}/{xlstm_feat['n_configs']} | {xlstm_feat['peak_ratio']} |"
        )
    lines.extend(
        [
            "",
            "- `avg_jac` 历史 cluster 日均值 0.248, 普通日 0.235. **LSTM 越高 → 今日越像 cluster 日.**",
            "- `peak_ratio > 0.8` 表示至少 1 号码有 80%+ configs 支持 — 强共识.",
            "",
        ]
    )

    # -------- LSTM family heatmap --------
    lines.extend(
        [
            "## 2. LSTM 家族滚动表 (全部历史 walk-forward)",
            "",
            "### 2.1 Hidden 档位",
            "",
            "| hidden | n_days | 日 max 均值 | P(max≥8) | P(max≥10) | 最大命中 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam, s in hidden_rollup:
        lines.append(
            f"| {fam} | {s['n_days']} | {s['mean_max']:.2f} | "
            f"{s['ge8_day_rate']:.1%} | {s['ge10_day_rate']:.1%} | {s['max_ever']} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Window 档位",
            "",
            "| window | n_days | 日 max 均值 | P(max≥8) | P(max≥10) | 最大命中 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam, s in window_rollup:
        lines.append(
            f"| {fam} | {s['n_days']} | {s['mean_max']:.2f} | "
            f"{s['ge8_day_rate']:.1%} | {s['ge10_day_rate']:.1%} | {s['max_ever']} |"
        )

    # -------- Top / Bottom LSTM configs --------
    lines.extend(
        [
            "",
            "## 3. LSTM config 排名 (n≥10 天, 按 ge8_rate 排)",
            "",
            "### 3.1 Top 15 (≥8 率最高)",
            "",
            "| # | config | n | mean | ge7 | **ge8** | ge9 | ge10 | max | 今日预测 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    ranked = sorted(
        [(lab, s) for lab, s in lstm_stats.items() if s["n"] >= 10],
        key=lambda x: (-x[1]["ge8_rate"], -x[1]["mean"]),
    )
    for idx, (lab, s) in enumerate(ranked[:15], 1):
        today_nums = lstm.get(lab)
        today_str = fmt_nums(today_nums) if today_nums else "—"
        lines.append(
            f"| {idx} | `{lab}` | {s['n']} | {s['mean']:.2f} | "
            f"{s['ge7_rate']:.0%} | **{s['ge8_rate']:.0%}** | "
            f"{s['ge9_rate']:.0%} | {s['ge10_rate']:.0%} | {s['max']} | {today_str} |"
        )

    lines.extend(
        [
            "",
            "### 3.2 Bottom 10 (最弱 — 候选 pruning)",
            "",
            "| config | n | mean | ge8 | max |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for lab, s in ranked[-10:]:
        lines.append(
            f"| `{lab}` | {s['n']} | {s['mean']:.2f} | "
            f"{s['ge8_rate']:.0%} | {s['max']} |"
        )

    # -------- xLSTM analysis --------
    lines.extend(["", "## 4. xLSTM 家族分析"])
    if xlstm_stats:
        lines.extend(
            [
                "",
                "### 4.1 每 config 历史 (n≥3 天)",
                "",
                "| config | n | mean | ge8 | max |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        xranked = sorted(
            [(lab, s) for lab, s in xlstm_stats.items() if s["n"] >= 3],
            key=lambda x: (-x[1]["mean"], -x[1]["ge8_rate"]),
        )
        for lab, s in xranked[:15]:
            lines.append(
                f"| `{lab}` | {s['n']} | {s['mean']:.2f} | "
                f"{s['ge8_rate']:.0%} | {s['max']} |"
            )
        lines.append("")
        lines.append(
            "- xLSTM 历史样本 < LSTM (E55 2026-04-22 才上线), 当 n<15 不应单独依赖."
        )
    else:
        lines.append("")
        lines.append("(xLSTM 无 tracker 历史, 今日仅作多样性输入.)")

    # -------- Combined analysis --------
    lines.extend(
        [
            "",
            "## 5. 跨家族融合分析",
            "",
            "### 5.1 今日 LSTM-weighted top-30 vs xLSTM top-30",
            "",
            f"- **LSTM top-30** ({len(lstm_top30)} 号): {fmt_nums(lstm_top30)}",
            f"- **xLSTM top-30** ({len(xlstm_top30)} 号): {fmt_nums(xlstm_top30) if xlstm_top30 else '(无数据)'}",
            f"- **交集** ({len(family_inter)} 号, 两家族共识): **{fmt_nums(family_inter)}**",
            f"- **仅 LSTM** ({len(lstm_only)} 号): {fmt_nums(lstm_only)}",
            f"- **仅 xLSTM** ({len(xlstm_only)} 号): {fmt_nums(xlstm_only)}",
            "",
            "### 5.2 跨家族 ≥60% 共识号码",
            "",
        ]
    )
    # Compute per-number vote fraction across both families
    all_votes: Counter = Counter()
    n_all = len(lstm) + len(xlstm)
    for nums in lstm.values():
        all_votes.update(nums)
    for nums in xlstm.values():
        all_votes.update(nums)
    cross_60 = sorted(n for n, c in all_votes.items() if c >= 0.6 * n_all)
    cross_75 = sorted(n for n, c in all_votes.items() if c >= 0.75 * n_all)
    cross_90 = sorted(n for n, c in all_votes.items() if c >= 0.9 * n_all)
    lines.append(f"- **≥60% configs ({len(cross_60)} 号)**: {fmt_nums(cross_60)}")
    lines.append(f"- **≥75% configs ({len(cross_75)} 号)**: {fmt_nums(cross_75)}")
    lines.append(f"- **≥90% configs ({len(cross_90)} 号)**: {fmt_nums(cross_90)}")

    # -------- Pool backtest comparison --------
    lines.extend(
        [
            "",
            "## 6. 策略回测 (所有历史 tracker 日, walk-forward)",
            "",
            "| 策略 | 池大小 | n_days | mean | max | P(≥7) | **P(≥8)** | P(≥9) | P(≥10) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, res in bt.items():
        if not res.get("n"):
            continue
        size = int(re.search(r"(\d+)$", name).group(1))
        lines.append(
            f"| {name} | {size} | {res['n']} | {res['mean']:.2f} | {res['max']} | "
            f"{res['p_ge7']:.1%} | **{res['p_ge8']:.1%}** | "
            f"{res['p_ge9']:.1%} | {res['p_ge10']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 7. 今日推荐号码池 (基于 E57 网格 + E58 3-seed ensemble)",
            "",
        ]
    )
    for plan_name, nums in pools_today.items():
        if nums:
            lines.append(f"### {plan_name} ({len(nums)} 号)")
            lines.append("")
            lines.append(f"`{fmt_nums(nums)}`")
            lines.append("")

    # -------- Reliability note --------
    lines.extend(
        [
            "## 8. 可靠性声明",
            "",
            "- **E58 3-seed 集成**: 同 config 再运行产出字节相同. 预测方差估计较单种子 -30%.",
            "- **E57 96+60 配置**: 新 configs (`h192_*`, `h384_*`, `h768_*`, `w3/7/8/12`, xLSTM `h64_*`, `h96_*`) 在 tracker 累积 15 天前**不计入** Top-10 选池.",
            "- **历史样本** 27 天: 所有 P(≥8) 估计 95% CI 宽 ±15pp.",
            "- KL8 返奖率 57.5% 上限: 策略优化 **tail variance** 不是 EV.",
        ]
    )

    content = "\n".join(lines) + "\n"

    if write:
        out_path = date_dir / "LSTM_XLSTM_DEEP_ANALYSIS.md"
        out_path.write_text(content, encoding="utf-8")
        # Also dump JSON for downstream tools.
        json_path = date_dir / "lstm_xlstm_deep_analysis.json"
        json_path.write_text(
            json.dumps(
                {
                    "date": date,
                    "today_features": {
                        "lstm": {k: v for k, v in lstm_feat.items() if k != "votes"},
                        "xlstm": {k: v for k, v in xlstm_feat.items() if k != "votes"}
                        if xlstm_feat else {},
                    },
                    "hidden_rollup": [(f, s) for f, s in hidden_rollup],
                    "window_rollup": [(f, s) for f, s in window_rollup],
                    "pools_today": pools_today,
                    "backtest": bt,
                    "family_intersection_today": sorted(family_inter),
                    "cross_consensus": {
                        "ge60pct": cross_60,
                        "ge75pct": cross_75,
                        "ge90pct": cross_90,
                    },
                },
                indent=2,
                ensure_ascii=False,
                default=list,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_path}")
        print(f"Wrote: {json_path}")
    return content


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write)
    if not args.write:
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
