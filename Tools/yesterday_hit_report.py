"""Yesterday hit recap — summarize each method's group-level hits against yesterday's actual draw.

Writes ``YESTERDAY_HITS.md`` into today's kl8 forecast directory with a single
summary table per method: group count, numbers per group, max/mean hits, hit rate,
and distribution of groups achieving at least k hits.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

# (method_name, filename, numbers-per-group). None pool_size → inferred from CSV width.
METHODS: list[tuple[str, str]] = [
    ("lstm_predictions", "lstm_predictions.csv"),
    ("xlstm_predictions", "xlstm_predictions.csv"),
]

DIST_THRESHOLDS: tuple[int, ...] = (3, 4, 5, 6, 7, 8)
MIN_TRACKED_HIT_RATE = 0.30


@dataclass(frozen=True)
class MethodStats:
    name: str
    n_groups: int
    pool_per_group: int
    max_hit: int
    mean_hit: float
    hit_rate: float  # mean of each group's hits / actual unique pool size
    dist: dict[int, int]  # threshold -> count of groups with hits >= threshold
    best_group_id: str
    best_group_hits: list[int]
    pool_sizes: tuple[int, ...] = ()
    best_group_size: int = 0


def _validated_pool(values: object) -> tuple[int, ...] | None:
    """Normalize a real lottery pool, rejecting malformed or out-of-range values."""
    if not isinstance(values, (list, tuple, set, frozenset)) or not values:
        return None
    pool = set()
    for value in values:
        if isinstance(value, bool):
            return None
        try:
            number = int(value)
        except (ValueError, TypeError, OverflowError):
            return None
        if not 1 <= number <= 80 or (not isinstance(value, str) and value != number):
            return None
        pool.add(number)
    return tuple(sorted(pool)) or None


def _fixed_pool_tail_probability(size: int, threshold: int) -> float:
    """Exact Hypergeom(N=80, K=20, n=size) tail for a predeclared pool."""
    return sum(
        comb(20, hits) * comb(60, size - hits)
        for hits in range(max(threshold, size - 60, 0), min(size, 20) + 1)
    ) / comb(80, size)


def _scored_distinct_pools(
    yesterday_dir: Path, actual: set[int]
) -> tuple[list[dict], int, int]:
    """Score actual numbers once per distinct pool, retaining every method alias."""
    path = yesterday_dir / "ALL_METHODS_PREDICTIONS.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], 0, 0
    if not isinstance(data, dict) or not isinstance(data.get("predictions"), list):
        return [], 0, 0
    by_pool: dict[tuple[int, ...], dict] = {}
    valid = invalid = 0
    for pred in data["predictions"]:
        pool = _validated_pool(pred.get("numbers")) if isinstance(pred, dict) else None
        if pool is None:
            invalid += 1
            continue
        valid += 1
        if pool not in by_pool:
            hits = sorted(set(pool) & actual)
            by_pool[pool] = {
                "pool": frozenset(pool),
                "size": len(pool),
                "hits": len(hits),
                "rate": len(hits) / len(pool),
                "hit_numbers": hits,
                "aliases": [],
                "categories": set(),
            }
        row = by_pool[pool]
        row["aliases"].append(str(pred.get("method", "未命名")))
        row["categories"].add(str(pred.get("category") or "未分类"))
    scored = sorted(
        by_pool.values(),
        key=lambda row: (-row["rate"], -row["hits"], row["aliases"][0]),
    )
    return scored, valid, invalid


def _high_hit_summary_section(yesterday_dir: Path, actual: set[int]) -> str:
    scored, valid, invalid = _scored_distinct_pools(yesterday_dir, actual)
    if not scored:
        return ""
    lines = [
        "## 昨日 40%+ / 45%+ 命中摘要（真实单池、别名合并）",
        "",
        f"**{valid} 个有效方法条目 / {len(scored)} 个不同号码池**；无效/空池: {invalid}。",
        "“不同号码池”仅指号码集合不同，不表示统计独立。按实际去重号码数计算 hits/size，忽略陈旧 size 字段。",
        "",
        "| 昨日阈值 | 方法条目数（含别名） | 不同号码池数 |",
        "|---|---:|---:|",
    ]
    for percent in (40, 45, 50):
        passing = [s for s in scored if s["hits"] * 100 >= percent * s["size"]]
        lines.append(
            f"| ≥{percent}% | {sum(len(s['aliases']) for s in passing)} | {len(passing)} |"
        )
    lines.extend(
        [
            "",
            "固定单个 20 号池的精确随机基线（Hypergeom(80,20,20)）：",
            f"- ≥40% = ≥8/20：{_fixed_pool_tail_probability(20, 8):.3%}；"
            f"≥45% = ≥9/20：{_fixed_pool_tail_probability(20, 9):.3%}；"
            f"≥50% = ≥10/20：{_fixed_pool_tail_probability(20, 10):.3%}。",
            "- 其他池大小用 ceil(阈值 × size) 单独计算；下表基线是预先固定单池的概率，不能当作事后从全部方法挑冠军的显著性。",
            "- 本节为事后单日结果，不代表次日命中能力；多组平均、多组最大值和单池命中率不能混用。",
            "",
            "| 方法 / 同池别名 | 实际命中/池 | 昨日命中率 | 该大小随机 P(≥40%) | 该大小随机 P(≥45%) | 命中号码 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    passing = [s for s in scored if s["hits"] * 100 >= 40 * s["size"]]
    for row in passing:
        size = row["size"]
        p40 = _fixed_pool_tail_probability(size, (40 * size + 99) // 100)
        p45 = _fixed_pool_tail_probability(size, (45 * size + 99) // 100)
        names = " / ".join(f"`{name}`" for name in row["aliases"])
        hits = ",".join(f"{n:02d}" for n in row["hit_numbers"])
        lines.append(
            f"| {names} | {row['hits']}/{size} | **{row['rate']:.1%}** | {p40:.3%} | {p45:.3%} | {hits} |"
        )
    if not passing:
        lines.append("| 昨日无有效池达到 40% | — | — | — | — | — |")
    return "\n".join(lines) + "\n\n"


def load_actual_draw(date_str: str) -> set[int] | None:
    if not DATA_FILE.exists():
        return None
    with DATA_FILE.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("date") == date_str:
                nums: set[int] = set()
                for i in range(1, 21):
                    val = row.get(f"num_{i}", "").strip()
                    if val:
                        nums.add(int(val))
                return nums if len(nums) == 20 else None
    return None


def find_previous_draw_date(today_str: str) -> str | None:
    """Return the latest draw date strictly before ``today_str`` using ``issue``
    as the canonical time-axis (so 春节/国庆 multi-day gaps are handled
    correctly — "yesterday" means previous *issue*, not previous calendar day)."""
    if not DATA_FILE.exists():
        return None
    candidates: list[tuple[int, str]] = []
    with DATA_FILE.open(newline="") as f:
        for row in csv.DictReader(f):
            d = (row.get("date") or "").strip()
            if not d or d >= today_str:
                continue
            try:
                issue = int(row.get("issue", "0") or 0)
            except ValueError:
                issue = 0
            candidates.append((issue, d))
    if not candidates:
        return None
    candidates.sort(key=lambda r: (r[0], r[1]))
    return candidates[-1][1]


def parse_groups(path: Path) -> list[tuple[str, list[int]]]:
    """Return [(group_id, [numbers])].

    Header-aware parsing: columns named ``num_*`` carry lottery numbers; group id
    uses the first of ``group_idx`` / ``groups`` / ``window`` / ``source_date``
    column present, else the first column. Non-``num_*`` columns (e.g.
    ``cm_count``) are ignored even if numeric.
    """
    groups: list[tuple[str, list[int]]] = []
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return groups
        header_norm = [h.strip() for h in header]
        num_cols = [i for i, h in enumerate(header_norm) if h.startswith("num_")]
        gid_col = 0
        for key in ("group_idx", "groups", "window", "source_date"):
            if key in header_norm:
                gid_col = header_norm.index(key)
                break
        for row in reader:
            if not row:
                continue
            gid = row[gid_col].strip() if gid_col < len(row) else row[0].strip()
            nums: list[int] = []
            if num_cols:
                indices: list[int] = num_cols
            else:
                indices = list(range(1, len(row)))
            for idx in indices:
                if idx >= len(row):
                    continue
                cell = row[idx].strip()
                if not cell:
                    continue
                try:
                    nums.append(int(cell))
                except ValueError:
                    continue
            if nums:
                groups.append((gid, nums))
    return groups


def compute_method_stats(
    name: str, groups: list[tuple[str, list[int]]], actual: set[int]
) -> MethodStats | None:
    groups = [
        (gid, list(pool)) for gid, nums in groups if (pool := _validated_pool(nums))
    ]
    if not groups:
        return None
    pool = max(len(nums) for _, nums in groups)
    hits_per_group = [
        (gid, sum(1 for n in nums if n in actual), nums) for gid, nums in groups
    ]
    counts = [h for _, h, _ in hits_per_group]
    best = max(hits_per_group, key=lambda t: t[1])
    dist = {k: sum(1 for c in counts if c >= k) for k in DIST_THRESHOLDS}
    mean_hit = sum(counts) / len(counts)
    return MethodStats(
        name=name,
        n_groups=len(groups),
        pool_per_group=pool,
        max_hit=max(counts),
        mean_hit=mean_hit,
        hit_rate=sum(h / len(nums) for _, h, nums in hits_per_group) / len(groups),
        dist=dist,
        best_group_id=best[0],
        best_group_hits=sorted(n for n in best[2] if n in actual),
        pool_sizes=tuple(sorted({len(nums) for _, nums in groups})),
        best_group_size=len(best[2]),
    )


DENSITY_SOTA_KEYS = [
    # E83 自适应 meta-selector (v4.35.0 新 SOTA, 优先展示)
    (
        "meta_K20_decay03_20 (E83c★★★★★ 新SOTA mean=6.41 density=32.1% P≥10=2.9%)",
        "meta_K20_decay03_20",
    ),
    ("meta_K7_mean_20 (E83 P≥8=29.4% size=20)", "meta_K7_mean_20"),
    ("meta_K10_mean_20 (E83 Pareto-dominant size=20)", "meta_K10_mean_20"),
    ("meta_K7_pge8_20 (E83 P≥8 双轨)", "meta_K7_pge8_20"),
    ("meta_K14_decay03_20 (E83c size=20)", "meta_K14_decay03_20"),
    ("meta_K10_jackpot_20 (E83e jackpot-aware)", "meta_K10_jackpot_20"),
    ("meta_regime_ag_20 (E83d AG-concentration regime)", "meta_regime_ag_20"),
    ("meta_K7_mean_22 (E83 size=22 P≥7=52.9%)", "meta_K7_mean_22"),
    # E82 AG-fusion (v4.34.0)
    (
        "ag_lstm_beta10_sel17_ov3_20 (E82 mode-A size=20 P≥8=23.5%)",
        "ag_lstm_beta10_sel17_ov3_20",
    ),
    ("ag_blk3_core17_ag3_20 (E82c P≥9=8.8%)", "ag_blk3_core17_ag3_20"),
    ("ag_blk3_core15_ag5_ov2_22 (E82c size=22 P≥8=29.4%)", "ag_blk3_core15_ag5_ov2_22"),
    (
        "ag_w_blk3_a05b15_sel17_ov5_22 (E82e weighted size=22)",
        "ag_w_blk3_a05b15_sel17_ov5_22",
    ),
    # E84 triple fusion (v4.34.0)
    (
        "triple_lstmHeavy_sel17_ov3_20 (E84 LSTM+xLSTM+AG mean=6.09)",
        "triple_lstmHeavy_sel17_ov3_20",
    ),
    ("triple_blk3_sel17_ov5_22 (E84 size=22 P≥8=23.5%)", "triple_blk3_sel17_ov5_22"),
    # size=20 — 最高密度池 (长期命中率>30%)
    (
        "lstm_staple_b1_sel17_overdue3_20 (E81★★ size=20 密度31.0% mean=6.21)",
        "lstm_staple_b1_sel17_overdue3_20",
    ),
    (
        "lstm_staple_b1_sel18_overdue2_20 (E81 size=20 密度30.4%)",
        "lstm_staple_b1_sel18_overdue2_20",
    ),
    (
        "lstm_staple_b1_sel16_overdue4_20 (E81 size=20 密度30.3%)",
        "lstm_staple_b1_sel16_overdue4_20",
    ),
    (
        "lstm_blk3_sel15_overdue5_20 (E80/E81 size=20 密度30.1% P≥8=23.5%)",
        "lstm_blk3_sel15_overdue5_20",
    ),
    (
        "lstm_staple_b1_sel15_overdue5_20 (E79 size=20 密度30.0% P≥8=23.5%)",
        "lstm_staple_b1_sel15_overdue5_20",
    ),
    # size=22
    (
        "lstm_staple_b075_sel15_overdue7_22 (E79 staple size=22 P≥8=32.4%)",
        "lstm_staple_b075_sel15_overdue7_22",
    ),
    ("lstm_sel_prod_b5_22 (E78 prod-score size=22 mean=6.45)", "lstm_sel_prod_b5_22"),
    # size=25
    ("lstm_sel25_25 (E72★ P≥10=22.6%)", "lstm_sel25_25"),
    ("lstm_sel22_overdue3_25 (E75★ mean=7.41)", "lstm_sel22_overdue3_25"),
    ("lstm_sel_prod_b3_25 (E78 prod-score size=25 P≥8=41.9%)", "lstm_sel_prod_b3_25"),
    # size=28
    ("lstm_sel25_overdue3_28 (E76★ mean=7.88 P≥8=48.5%)", "lstm_sel25_overdue3_28"),
    ("lstm_sel23_overdue5_28 (E76 P≥8=54.5%)", "lstm_sel23_overdue5_28"),
    (
        "lstm_staple_b075_sel21_overdue7_28 (E79 staple size=28 P≥8=61.8%)",
        "lstm_staple_b075_sel21_overdue7_28",
    ),
    # size=30
    ("lstm_sel27_overdue3_30 (E76★★ mean=8.33 P≥8=63.6%)", "lstm_sel27_overdue3_30"),
    ("lstm_sel25_overdue5_30 (E76★★ mean=8.33 P≥8=60.6%)", "lstm_sel25_overdue5_30"),
    (
        "lstm_staple_b2_sel23_overdue7_30 (E79 staple size=30 P≥8=73.5%)",
        "lstm_staple_b2_sel23_overdue7_30",
    ),
    # size=32
    ("lstm_sel27_overdue5_32 (E77★ mean=8.85 P≥8=79.4%)", "lstm_sel27_overdue5_32"),
    (
        "lstm_staple_b075_sel25_overdue7_32 (E79 staple size=32 P≥10=38.2%)",
        "lstm_staple_b075_sel25_overdue7_32",
    ),
    # size=35
    ("lstm_sel30_overdue5_35 (E77★★★ mean=9.47 P≥8=85.3%)", "lstm_sel30_overdue5_35"),
    (
        "lstm_staple_b025_sel28_overdue7_35 (E79★★★ density size=35)",
        "lstm_staple_b025_sel28_overdue7_35",
    ),
    (
        "lstm_staple_b1_sel28_overdue7_35 (E79 jackpot size=35)",
        "lstm_staple_b1_sel28_overdue7_35",
    ),
]


def collect_density_sota_stats(
    yesterday_dir: Path, actual: set[int]
) -> list[MethodStats]:
    json_path = yesterday_dir / "lstm_density_optimizer.json"
    if not json_path.exists():
        return []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    candidates = data.get("today_candidates", {})
    stats: list[MethodStats] = []
    listed_keys: set[str] = set()
    for display_name, key in DENSITY_SOTA_KEYS:
        entry = candidates.get(key)
        if entry is None:
            continue
        pool = _validated_pool(entry.get("pool"))
        if not pool:
            continue
        hits = [n for n in pool if n in actual]
        h = len(hits)
        n = len(pool)
        dist = {k: (1 if h >= k else 0) for k in DIST_THRESHOLDS}
        stats.append(
            MethodStats(
                name=display_name,
                n_groups=1,
                pool_per_group=n,
                max_hit=h,
                mean_hit=float(h),
                hit_rate=h / n if n else 0.0,
                dist=dist,
                best_group_id="g1",
                best_group_hits=sorted(hits),
            )
        )
        listed_keys.add(key)

    # E93: dynamically include any *high-density* strategy that the hardcoded
    # list misses (≥35% hit rate). This surfaces newly-registered strategies
    # like ``recency_top*``, ``blend_*`` and ``nf_*`` without requiring an
    # update to ``DENSITY_SOTA_KEYS`` for every experiment.
    for key, entry in sorted(candidates.items()):
        if key in listed_keys:
            continue
        pool = _validated_pool(entry.get("pool"))
        if not pool:
            continue
        hits = [n for n in pool if n in actual]
        h = len(hits)
        n = len(pool)
        rate = h / n if n else 0.0
        if rate < 0.35:  # for a 20-number pool this means at least 7 hits
            continue
        dist = {k: (1 if h >= k else 0) for k in DIST_THRESHOLDS}
        stats.append(
            MethodStats(
                name=f"{key} (auto, ≥35%)",
                n_groups=1,
                pool_per_group=n,
                max_hit=h,
                mean_hit=float(h),
                hit_rate=rate,
                dist=dist,
                best_group_id="g1",
                best_group_hits=sorted(hits),
            )
        )
    return stats


def collect_stats(yesterday_dir: Path, actual: set[int]) -> list[MethodStats]:
    stats: list[MethodStats] = []
    for name, fname in METHODS:
        path = yesterday_dir / fname
        if not path.exists():
            continue
        groups = parse_groups(path)
        s = compute_method_stats(name, groups, actual)
        if s is not None:
            stats.append(s)
    stats.extend(collect_density_sota_stats(yesterday_dir, actual))
    return stats


def render_markdown(
    yesterday: str,
    actual: set[int],
    stats: list[MethodStats],
    *,
    high_hit_summary: str = "",
) -> str:
    lines: list[str] = []
    lines.append(f"# 昨日日报命中回顾 — {yesterday}")
    lines.append("")
    lines.append(
        f"**昨日实际开奖** (20号): {', '.join(f'{n:02d}' for n in sorted(actual))}"
    )
    lines.append("")
    lines.append("**基线命中率**: 25.0% (20/80)")
    lines.append("")
    if high_hit_summary:
        lines.append(high_hit_summary)
    lines.append("## 方法组统计（单池与多组平均分列）")
    lines.append("")
    tracked_stats = [s for s in stats if s.hit_rate > MIN_TRACKED_HIT_RATE]
    fallback_used = False
    if not tracked_stats:
        # No strategy hit > 30% (low-hit day). Fall back to top-5 by hit_rate so
        # the user can still see how SOTA strategies performed today.
        # Skip raw lstm_predictions / xlstm_predictions multi-config rows since
        # those are uninformative (96 configs, all averaged).
        single_pool = [s for s in stats if s.n_groups == 1]
        if not single_pool:
            single_pool = stats
        tracked_stats = sorted(
            single_pool,
            key=lambda x: (
                x.hit_rate,
                (x.max_hit / x.pool_per_group) if x.pool_per_group else 0,
            ),
            reverse=True,
        )[:5]
        fallback_used = True
        if tracked_stats:
            lines.append(
                "> ⚠️ **低命中日提醒**: 今日无策略命中率 >30% (基线25%). 以下展示前5方案的实际命中情况, "
                "便于跟踪信号衰减.\n"
            )
        else:
            lines.append("_未找到可回顾的方法文件。_")
            return "\n".join(lines) + "\n"

    header = (
        "| 方法 | 组数 | 每组号码 | 最大命中/对应池 | 最大/池 | 平均命中 | 命中率（多组平均） | vs基线 | "
        + " | ".join(f"≥{k}" for k in DIST_THRESHOLDS)
        + " | 最佳组 | 最佳命中号码 |"
    )
    sep = "|" + "|".join(["---"] * (10 + len(DIST_THRESHOLDS))) + "|"
    lines.append(header)
    lines.append(sep)

    # Rank by average per-group rate, with best-group rate only as a tie-break.
    for s in sorted(
        tracked_stats,
        key=lambda x: (
            x.hit_rate,
            x.max_hit / x.pool_per_group if x.pool_per_group else 0,
        ),
        reverse=True,
    ):
        lift_pp = (s.hit_rate - 0.25) * 100
        best_size = s.best_group_size or s.pool_per_group
        max_rate = (s.max_hit / best_size) if best_size else 0.0
        sizes = (
            "/".join(map(str, s.pool_sizes)) if s.pool_sizes else str(s.pool_per_group)
        )
        dist_cells = " | ".join(str(s.dist[k]) for k in DIST_THRESHOLDS)
        hits_str = (
            ",".join(f"{n:02d}" for n in s.best_group_hits)
            if s.best_group_hits
            else "-"
        )
        lines.append(
            f"| {s.name} | {s.n_groups} | {sizes} | {s.max_hit}/{best_size} | "
            f"{max_rate * 100:.1f}% | "
            f"{s.mean_hit:.2f} | {s.hit_rate * 100:.1f}% | {lift_pp:+.1f}pp | "
            f"{dist_cells} | {s.best_group_id} | {hits_str} |"
        )

    lines.append("")
    # SOTA single-pool summary table — all density optimizer strategies
    sota_stats = [
        s
        for s in tracked_stats
        if s.n_groups == 1
        and any(
            tag in s.name
            for tag in (
                "E72",
                "E75",
                "E76",
                "E77",
                "E78",
                "E79",
                "E80",
                "E81",
                "E82",
                "E83",
                "E84",
                "meta_",
            )
        )
    ]
    if sota_stats:
        title = "## ★ SOTA 昨日验证摘要" + (
            "" if not fallback_used else " (低命中日, 展示前5)"
        )
        lines.append(title)
        lines.append("")
        lines.append("| 策略 | 池大小 | 昨日命中 | 命中率 | vs基线 |")
        lines.append("|---|---:|---:|---:|---:|")
        for s in sorted(
            sota_stats, key=lambda x: (x.hit_rate, x.max_hit), reverse=True
        ):
            vs = (s.hit_rate - 0.25) * 100
            ge8 = "✅" if s.max_hit >= 8 else ""
            lines.append(
                f"| `{s.name}` | {s.pool_per_group} | **{s.max_hit}** {ge8} | {s.hit_rate * 100:.1f}% | {vs:+.1f}pp |"
            )
        lines.append("")

    lines.append("**说明**:")
    lines.append(
        "- `最大/池` = 最大命中组的命中数 ÷ 该组实际号码数；不同池大小、组数的随机尾概率不同，不能仅按该比例宣称更强。"
    )
    if fallback_used:
        lines.append(
            "- ⚠️ **今日命中率 ≤30%** (低命中日). 默认筛选已禁用, 改为展示前 5 名以便跟踪信号衰减."
        )
    else:
        lines.append("- 跟踪阈值: `命中率` 必须 >30%; 30.0% 及以下已过滤.")
    lines.append("- 排序按 `命中率` 降序, 同分再看 `最大/池`.")
    lines.append(
        "- `≥k` 列表示该方法中命中数 ≥ k 的组数；多组最大值包含多次尝试，须匹配组数与重叠结构再比较。"
    )
    lines.append(
        "- `命中率` 为每组 hits/size 的平均；`vs基线` 是该平均相对随机 25% 的差 (pp = 百分点)。"
    )
    lines.append(
        "- SOTA 策略为**单池** (组数=1), 来源: `lstm_density_optimizer.json` today_candidates."
    )
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# E97 multi-tier rendering helpers
# ----------------------------------------------------------------------
def _e97_multi_ticket_section(yesterday_dir: Path, actual: set[int]) -> list[str]:
    """Report only valid E97 tickets; missing pools are unavailable observations."""
    mt_path = yesterday_dir / "e97_multi_ticket.json"
    try:
        mt = json.loads(mt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = []
    missing = []
    for label, name_key, pool_key in (
        ("P1", "p1_name", "p1_pool"),
        ("P2", "p2_name", "p2_pool"),
        ("P3", "p3_name", "p3_pool"),
    ):
        pool = _validated_pool(mt.get(pool_key))
        if not pool:
            missing.append(label)
            continue
        hits = sorted(set(pool) & actual)
        rows.append((label, mt.get(name_key, "-"), pool, hits))
    count = len(rows)
    lines = [
        "",
        "---",
        "",
        f"## 🎫 Tier 2 — E97 Multi-Ticket (有效 {count}/3 注)",
        "",
    ]
    if missing:
        lines.append(f"**缺失/无效**: {'、'.join(missing)}；不计作 0 命中票。")
    if not rows:
        lines.append("无有效票，无法计算多票最大命中。")
        return lines
    max_hits = max(len(row[3]) for row in rows)
    lines.extend(
        [
            "",
            "| 注 | 名称 | size | 命中 | 命中率 | vs基线 | 命中号 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for label, name, pool, hits in rows:
        rate = len(hits) / len(pool) * 100
        flag = " 🏆" if len(hits) == max_hits and max_hits > 0 else ""
        hit_str = ",".join(f"{n:02d}" for n in hits) or "-"
        lines.append(
            f"| {label}{flag} | `{name}` | {len(pool)} | **{len(hits)}** | "
            f"{rate:.1f}% | {rate - 25:+.1f}pp | {hit_str} |"
        )
    winners = [row for row in rows if len(row[3]) == max_hits]
    details = "、".join(
        f"{label}: {len(hits)}/{len(pool)} ({len(hits) / len(pool):.1%})"
        for label, _, pool, hits in winners
    )
    lines.append(f"\n**max-of-{count} 命中**: {details}。按实际有效票数计算。")
    union = set().union(*(set(row[2]) for row in rows))
    u_hits = len(union & actual)
    lines.append(
        f"**{count} 注并集**: size={len(union)}, 命中 {u_hits} = {u_hits / len(union):.1%}。"
        "多票最大值和并集均不是单个固定 20 号池的命中率。"
    )
    return lines


def _e97_hyper_consensus_section(yesterday_dir: Path, actual: set[int]) -> list[str]:
    """Tier 3: E97 Hyper-Consensus (intersection anchor + supplement pools)."""
    hc_path = yesterday_dir / "e97_hyper_consensus.json"
    if not hc_path.exists():
        return []
    try:
        hc = json.loads(hc_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    lines: list[str] = []
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 🔍 Tier 3 — E97 Hyper-Consensus (top-K 交集锚池)")
    lines.append("")
    lines.append("| 类型 | size | 命中 | 命中率 | 命中号 |")
    lines.append("|---|---:|---:|---:|---|")
    # intersections + unions
    for kind_label, key in (
        ("交集 top-3", ("intersections", "top_3")),
        ("交集 top-5", ("intersections", "top_5")),
        ("并集 top-3", ("unions", "top_3")),
        ("并集 top-5", ("unions", "top_5")),
    ):
        outer, inner = key
        nums = (hc.get(outer) or {}).get(inner) or []
        if not nums:
            continue
        hits = sorted(n for n in nums if n in actual)
        rate = len(hits) / len(nums) * 100 if nums else 0.0
        hit_str = ",".join(f"{n:02d}" for n in hits) if hits else "-"
        flag = " 🔥" if rate >= 50 else (" ✅" if rate >= 40 else "")
        lines.append(
            f"| {kind_label}{flag} | {len(nums)} | **{len(hits)}** | {rate:.1f}% | {hit_str} |"
        )
    # supplement pools
    supp = hc.get("supplement_pools") or {}
    for name, nums in sorted(supp.items()):
        if not nums:
            continue
        hits = sorted(n for n in nums if n in actual)
        rate = len(hits) / len(nums) * 100 if nums else 0.0
        hit_str = ",".join(f"{n:02d}" for n in hits) if hits else "-"
        flag = " 🔥" if rate >= 50 else (" ✅" if rate >= 40 else "")
        lines.append(
            f"| `{name}`{flag} | {len(nums)} | **{len(hits)}** | {rate:.1f}% | {hit_str} |"
        )
    return lines


def _e97_calendar_section() -> list[str]:
    """Show recent cached E97 observations, with separate valid denominators."""
    tracker_path = PRED_BASE / "_hyper_consensus_tracker.json"
    try:
        raw = json.loads(tracker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    days = raw.get("days") or {}
    if not days:
        return []
    lines = [
        "",
        "---",
        "",
        "## 📅 Tier 4 — 50%+/60%+ 历史日历（最近 60 条记录）",
        "",
        "> 交集只统计非空池；多票仅统计含有效每票 size/hits 的记录。"
        "有效票数按 size>0 计算；缺失或旧缓存无法核验的记录不记为失败。"
        "多票最高比例是多次尝试结果，不等同单池概率。",
        "",
        "| 日期 | i3 size/hit/rate | u3 size/hit/rate | 有效票中最大命中/实际池 | i3≥50% | i3≥60% | 多票最高比例≥50% |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    n50_i3 = n60_i3 = n50_mt = n_i3 = n_mt = 0
    dates = sorted(days)[-60:]
    for date in dates:
        entry = days[date]
        i3s = entry.get("intersect_top_3_size", 0)
        i3h = entry.get("intersect_top_3_hits", 0)
        i3r = i3h / i3s if i3s else None
        u3s = entry.get("union_top_3_size", 0)
        u3h = entry.get("union_top_3_hits", 0)
        i3_50 = "✅" if i3r is not None and i3r >= 0.5 else ""
        i3_60 = "🔥" if i3r is not None and i3r >= 0.6 else ""
        if i3r is not None:
            n_i3 += 1
            n50_i3 += i3r >= 0.5
            n60_i3 += i3r >= 0.6
        tickets = []
        for label in ("p1", "p2", "p3"):
            size = entry.get(f"mt_{label}_size")
            hits = entry.get(f"mt_{label}_hits")
            if (
                isinstance(size, int)
                and 0 < size <= 80
                and isinstance(hits, int)
                and 0 <= hits <= min(size, 20)
            ):
                tickets.append((size, hits))
        mt_50 = ""
        mt_str = "缺失/未核验"
        if tickets:
            n_mt += 1
            best_size, best_hits = max(tickets, key=lambda item: (item[1], -item[0]))
            mt_str = f"max-of-{len(tickets)}: {best_hits}/{best_size} ({best_hits / best_size:.0%})"
            any_ge50 = any(hits / size >= 0.5 for size, hits in tickets)
            mt_50 = "✅" if any_ge50 else ""
            n50_mt += any_ge50
        i3_str = f"{i3s}/{i3h}/{i3r:.0%}" if i3s else "—"
        u3_str = f"{u3s}/{u3h}/{u3h / u3s:.0%}" if u3s else "—"
        lines.append(
            f"| {date} | {i3_str} | {u3_str} | {mt_str} | {i3_50} | {i3_60} | {mt_50} |"
        )
    summary = []
    if n_i3:
        summary.extend(
            [
                f"i3≥50%: **{n50_i3}/{n_i3} ({n50_i3 / n_i3:.0%})**",
                f"i3≥60%: **{n60_i3}/{n_i3} ({n60_i3 / n_i3:.0%})**",
            ]
        )
    else:
        summary.append("i3: 无有效非空池")
    if n_mt:
        summary.append(f"多票最高比例≥50%: **{n50_mt}/{n_mt} ({n50_mt / n_mt:.0%})**")
    else:
        summary.append("多票: 无可核验记录")
    lines.extend(["", f"**汇总**: {len(dates)} 条记录 — " + "；".join(summary)])
    return lines


def render_extra_tiers(yesterday_dir: Path, actual: set[int]) -> str:
    """Append E97 multi-tier sections (Tier 2/3/4) to the recap."""
    parts: list[str] = []
    parts.extend(_e97_multi_ticket_section(yesterday_dir, actual))
    parts.extend(_e97_hyper_consensus_section(yesterday_dir, actual))
    parts.extend(_e97_calendar_section())
    return "\n".join(parts) + ("\n" if parts else "")


def _all_methods_top_hits_section(yesterday_dir: Path, actual: set[int]) -> str:
    """Rank distinct valid pools, retaining aliases without duplicate rows."""
    scored, valid, invalid = _scored_distinct_pools(yesterday_dir, actual)
    if not scored:
        return ""
    lines = [
        "",
        "---",
        "",
        "## 全方法命中 Top-20 不同号码池",
        "",
        f"{valid} 个有效方法条目 / {len(scored)} 个不同号码池；无效/空池: {invalid}。",
        "同池别名合并；不同号码池仍可能高度相关。排序为昨日事后表现，不据此排除或推荐次日方法。",
        "",
        "| # | 方法 / 同池别名 | 类别 | 实际池大小 | 命中/池 | 命中率 | 命中号码 |",
        "|---|------|------|--------|------|--------|---------|",
    ]
    for i, row in enumerate(scored[:20], 1):
        names = " / ".join(row["aliases"])
        categories = " / ".join(sorted(row["categories"]))
        hits = ",".join(f"{n:02d}" for n in row["hit_numbers"])
        lines.append(
            f"| {i} | {names} | {categories} | {row['size']} | "
            f"{row['hits']}/{row['size']} | **{row['rate']:.1%}** | {hits} |"
        )
    lines.append("")
    return "\n".join(lines)


def _top_methods_intersection_section(
    yesterday_dir: Path, actual: set, top_n: int = 10
) -> str:
    """E119 task 2 — intersection numbers of yesterday's top high-hit methods.

    Takes the ``top_n`` highest hit-rate methods (identical pools deduped to a
    single vote), votes their numbers, and shows the numbers carried by ≥2
    distinct pools — the "high-density intersection" — together with how many
    of them actually hit. Lets the user see, in retrospect, how good the
    intersection of high-hit methods was, and thus judge the same construction
    published forward-looking in TODAY_TOP_INTERSECTION.md.
    """
    scored, _, _ = _scored_distinct_pools(yesterday_dir, actual)
    top = scored[: max(top_n, 0)]
    if not top:
        return ""

    counts: Counter = Counter()
    for t in top:
        for n in t["pool"]:
            counts[n] += 1
    consensus = [
        (n, c)
        for n, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if c >= 2
    ]
    if not consensus:
        return ""

    hit_consensus = [(n, c) for n, c in consensus if n in actual]
    lines = [
        "",
        "---",
        "",
        f"## \U0001f91d 高命中方法交集号码 (昨日 Top-{len(top)} 不同池)",
        "",
        f"> 昨日命中率最高的 {len(top)} 个不同池 (同池合并只计一票) "
        "中被 ≥2 个池同时选中的号码 — 即理想的高密度交集号。"
        "✅=实际命中。前瞻同构版见今日 TODAY_TOP_INTERSECTION.md。"
        "⚠️ 交集为事后描述; 逐号下期命中概率仍恒 25% (i.i.d.)。",
        "",
    ]
    cells = []
    for n, c in consensus[:25]:
        mark = "✅" if n in actual else ""
        cells.append(f"**{n:02d}**×{c}{mark}")
    lines.append("- 交集号码 (号×池数, 票数降序): " + ", ".join(cells))
    lines.append(
        f"- 交集命中验证: **{len(hit_consensus)}/{len(consensus)}** "
        f"({len(hit_consensus) / len(consensus):.0%}) 个交集号实际开出"
    )
    top3 = [(n, c) for n, c in consensus if c >= 3]
    if top3:
        hit3 = sum(1 for n, _ in top3 if n in actual)
        lines.append(
            f"- 其中 ≥3 票的高共识号: {len(top3)} 个, 命中 {hit3} 个"
            f" ({hit3 / len(top3):.0%})"
        )
    lines.append("")
    return "\n".join(lines)


def write_stub(out_path: Path, yesterday: str, reason: str) -> None:
    out_path.write_text(
        f"# 昨日日报命中回顾 — {yesterday}\n\n_跳过: {reason}_\n",
        encoding="utf-8",
    )


def run(today: str) -> int:
    today_dt = datetime.strptime(today, "%Y-%m-%d")
    # Time-axis = ``issue``. "Yesterday" = previous *draw*, not previous calendar
    # day — handles 春节/国庆 11-day / 5-day holiday gaps.
    issue_yesterday = find_previous_draw_date(today)
    yesterday = issue_yesterday or (today_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    yesterday_dir = PRED_BASE / yesterday
    today_dir = PRED_BASE / today
    today_dir.mkdir(parents=True, exist_ok=True)
    out_path = today_dir / "YESTERDAY_HITS.md"

    if not yesterday_dir.exists():
        write_stub(out_path, yesterday, f"未找到昨日预测目录 {yesterday_dir}")
        print(f"[yesterday_hit_report] stub written (no prev dir): {out_path}")
        return 0

    actual = load_actual_draw(yesterday)
    if actual is None:
        write_stub(out_path, yesterday, "昨日开奖数据尚未在 kl8_data.csv 中找到")
        print(f"[yesterday_hit_report] stub written (no draw): {out_path}")
        return 0

    stats = collect_stats(yesterday_dir, actual)
    md = render_markdown(
        yesterday,
        actual,
        stats,
        high_hit_summary=_high_hit_summary_section(yesterday_dir, actual),
    )
    md += render_extra_tiers(yesterday_dir, actual)
    md += _all_methods_top_hits_section(yesterday_dir, actual)
    md += _top_methods_intersection_section(yesterday_dir, actual)
    out_path.write_text(md, encoding="utf-8")
    print(f"[yesterday_hit_report] wrote {out_path}  ({len(stats)} methods)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Yesterday hit recap for kl8 daily report"
    )
    parser.add_argument(
        "--date", type=str, default=None, help="今日日期 YYYY-MM-DD (默认今天)"
    )
    args = parser.parse_args()
    today = args.date or datetime.now().strftime("%Y-%m-%d")
    return run(today)


if __name__ == "__main__":
    sys.exit(main())
