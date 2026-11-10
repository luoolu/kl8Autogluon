"""E62 (v2): Daily SOTA recommender — single source of truth for "what to play today".

Reads ``lstm_density_optimizer.json`` produced by the density optimizer pipeline
(E67-E87) and surfaces per-metric SOTA pools in ``DAILY_SOTA.md``.

Three-track SOTA (pool size 25):
  - P(≥8) density track: highest probability of hitting ≥8 numbers
  - P(≥10) jackpot track: highest probability of hitting ≥10 numbers
  - Mean track: highest expected hits

Usage::

    python Tools/daily_sota_recommender.py --date 2026-04-30 --write
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
SOTA_HISTORY_PATH = FORECAST_ROOT / "_sota_history.json"

SIZE_GROUPS = (35, 32, 30, 28, 25, 22, 20)  # pool sizes to show, in order
MIN_TRACKED_HIT_RATE = 0.30  # 旧门槛: 仍用于参考表 / 排行榜 / AG 复核
# 「历史命中率靠前」列表的入选规则: 只看历史样本天数, 不看命中率。全部策略的历史
# 命中率都在 25% 附近, ">30%" 的门槛只会放进样本很短的偶然高值。
MIN_HISTORY_DAYS = 60
ACTION_POOL_SIZE = 20


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def gather_strategies(date: str) -> list[dict]:
    """Load pool_backtests from lstm_density_optimizer.json and attach today's pools."""
    date_dir = FORECAST_ROOT / date
    data = _load_json(date_dir / "lstm_density_optimizer.json")
    if not data:
        return []
    today_candidates: dict = data.get("today_candidates", {})
    items: list[dict] = []
    for r in data.get("pool_backtests", []):
        name = r.get("name", "")
        tc = today_candidates.get(name)
        today_pool = sorted(tc["pool"]) if tc and tc.get("pool") else None
        items.append(
            {
                "name": name,
                "size": int(round(r.get("avg_pool_size", 0))),
                "n_days": r.get("n", 0),
                "mean": r.get("mean", 0.0),
                "p_ge7": r.get("p_ge7", 0.0),
                "p_ge8": r.get("p_ge8", 0.0),
                "p_ge9": r.get("p_ge9", 0.0),
                "p_ge10": r.get("p_ge10", 0.0),
                "today_pool": today_pool,
                "days": r.get("days", []),
            }
        )
    return items


def hit_rate(item: dict) -> float:
    size = item.get("size") or 0
    return float(item.get("mean", 0.0)) / size if size else 0.0


def is_trackable(item: dict, *, min_hit_rate: float = MIN_TRACKED_HIT_RATE) -> bool:
    return hit_rate(item) > min_hit_rate


def has_enough_history(item: dict, *, min_days: int = MIN_HISTORY_DAYS) -> bool:
    """「历史命中率靠前」列表的入选规则: 历史样本 ≥ ``min_days`` 天 (不看命中率)."""
    return int(item.get("n_days") or 0) >= min_days


def hypergeom_tail_ge(size: int, threshold: int) -> float:
    """任意 ``size`` 号池命中 ≥ ``threshold`` 的精确概率 (80 选 20 均匀开奖, 与选号无关)."""
    return sum(
        comb(size, k) * comb(80 - size, 20 - k)
        for k in range(threshold, min(size, 20) + 1)
    ) / comb(80, 20)


def pick_sota(
    items: list[dict],
    *,
    size: int | None = None,
    target_size: int | None = None,
    min_days: int | None = None,
) -> dict[str, dict | None]:
    selected_size = size if size is not None else target_size
    if selected_size is None:
        raise TypeError("pick_sota requires size or target_size")
    min_hit_rate = MIN_TRACKED_HIT_RATE if size is not None else 0.0

    def admitted(it: dict) -> bool:
        # min_days 给定时按历史样本天数入选 (「历史命中率靠前」列表), 否则沿用命中率门槛。
        if min_days is not None:
            return has_enough_history(it, min_days=min_days)
        return hit_rate(it) > min_hit_rate

    pool = [
        it
        for it in items
        if (
            it["size"] == selected_size
            and admitted(it)
            and not (target_size is not None and it.get("is_baseline"))
        )
    ]
    if not pool:
        return (
            {}
            if target_size is not None
            else {"mean": None, "p_ge8": None, "p_ge10": None}
        )
    pool_with = [it for it in pool if it.get("today_pool")]
    src = pool_with if pool_with else pool
    picked = {
        "mean": max(src, key=lambda x: (x["mean"], x["p_ge8"], x["p_ge10"])),
        "p_ge8": max(src, key=lambda x: (x["p_ge8"], x["mean"], x["p_ge10"])),
        "p_ge10": max(src, key=lambda x: (x["p_ge10"], x["p_ge8"], x["mean"])),
    }
    if target_size is not None:
        picked["combined"] = max(
            pool, key=lambda x: (x["p_ge8"] + x["p_ge10"], x["mean"])
        )
    return picked


def pareto_frontier(items: list[dict], *, target_size: int) -> list[dict]:
    pool = [
        it for it in items if it["size"] == target_size and not it.get("is_baseline")
    ]
    front: list[dict] = []
    for item in pool:
        dominated = False
        for other in pool:
            if other is item:
                continue
            better_or_equal = (
                other.get("mean", 0.0) >= item.get("mean", 0.0)
                and other.get("p_ge8", 0.0) >= item.get("p_ge8", 0.0)
                and other.get("p_ge10", 0.0) >= item.get("p_ge10", 0.0)
            )
            strictly_better = (
                other.get("mean", 0.0) > item.get("mean", 0.0)
                or other.get("p_ge8", 0.0) > item.get("p_ge8", 0.0)
                or other.get("p_ge10", 0.0) > item.get("p_ge10", 0.0)
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(item)
    return front


def bootstrap_ci(
    hits: list[int], *, metric: str, n_boot: int = 1000
) -> tuple[float, float]:
    if not hits:
        return 0.0, 0.0
    rng = random.Random(20260430)

    def score(sample: list[int]) -> float:
        if metric == "mean":
            return float(mean(sample))
        if metric.startswith("p_ge"):
            threshold = int(metric.removeprefix("p_ge"))
            return sum(1 for h in sample if h >= threshold) / len(sample)
        raise ValueError(f"Unsupported metric: {metric}")

    vals = [
        score([hits[rng.randrange(len(hits))] for _ in hits]) for _ in range(n_boot)
    ]
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return lo, hi


def add_ci_to_items(items: list[dict], *, n_boot: int = 1000) -> None:
    for item in items:
        hits = list(item.get("hits") or [])
        for metric in ("mean", "p_ge8", "p_ge10"):
            lo, hi = bootstrap_ci(hits, metric=metric, n_boot=n_boot)
            item[f"ci_{metric}_lo"] = lo
            item[f"ci_{metric}_hi"] = hi


def pick_robust_sota(items: list[dict], *, target_size: int) -> dict[str, dict | None]:
    pool = [
        it
        for it in items
        if it["size"] == target_size and it.get("hits") and not it.get("is_baseline")
    ]
    if not pool:
        return {}
    for item in pool:
        if "ci_mean_lo" not in item:
            add_ci_to_items([item])
    return {
        "mean": max(pool, key=lambda x: (x["ci_mean_lo"], x["mean"])),
        "p_ge8": max(pool, key=lambda x: (x["ci_p_ge8_lo"], x["p_ge8"], x["mean"])),
        "p_ge10": max(pool, key=lambda x: (x["ci_p_ge10_lo"], x["p_ge10"], x["mean"])),
    }


def update_history(date: str, sota: dict[str, dict | None]) -> dict:
    history = _load_json(SOTA_HISTORY_PATH) or {"days": {}}
    history["days"][date] = {
        metric: {
            "name": s["name"],
            "mean": s["mean"],
            "p_ge8": s["p_ge8"],
            "p_ge10": s["p_ge10"],
        }
        for metric, s in sota.items()
        if s
    }
    SOTA_HISTORY_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False))
    return history


def fmt_pool(nums) -> str:
    if not nums:
        return "_(today pool missing — rerun density optimizer)_"
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def load_autogluon_counts(date: str) -> Counter[int]:
    path = FORECAST_ROOT / date / "predictions.csv"
    counts: Counter[int] = Counter()
    if not path.exists():
        return counts
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for i in range(1, 21):
                raw = row.get(f"number_{i}", "")
                try:
                    num = int(float(raw))
                except (TypeError, ValueError):
                    continue
                if 1 <= num <= 80:
                    counts[num] += 1
    return counts


def _parse_int(raw: object) -> int | None:
    try:
        num = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return None
    if 1 <= num <= 80:
        return num
    return None


def _top_numbers(counts: Counter[int], *, limit: int = 20) -> list[int]:
    return [
        num for num, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    ]


def _fmt_count_leaders(counts: Counter[int], total: int, *, limit: int = 8) -> str:
    if not counts or total <= 0:
        return "—"
    leaders = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return ", ".join(f"{num:02d}({cnt}/{total})" for num, cnt in leaders)


def _load_ranked_rows(
    date: str,
    filename: str,
    *,
    prefix: str,
    label_fields: tuple[str, ...],
) -> tuple[Counter[int], list[tuple[str, set[int]]]]:
    path = FORECAST_ROOT / date / filename
    counts: Counter[int] = Counter()
    rows: list[tuple[str, set[int]]] = []
    if not path.exists():
        return counts, rows
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, 1):
            nums: list[int] = []
            for i in range(1, 21):
                num = _parse_int(row.get(f"{prefix}_{i}"))
                if num is not None:
                    nums.append(num)
            if not nums:
                continue
            label = next(
                (str(row.get(k, "")).strip() for k in label_fields if row.get(k)), ""
            )
            rows.append((label or f"row{row_idx}", set(nums)))
            counts.update(nums)
    return counts, rows


def _load_sparse_top_rows(date: str) -> tuple[Counter[int], list[tuple[str, set[int]]]]:
    path = FORECAST_ROOT / date / "sparse_scores.csv"
    counts: Counter[int] = Counter()
    rows: list[tuple[str, set[int]]] = []
    if not path.exists():
        return counts, rows
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, 1):
            scored: list[tuple[float, int]] = []
            for key, raw in row.items():
                if not key.startswith("num_"):
                    continue
                try:
                    num = int(key.removeprefix("num_"))
                    score = float(str(raw).strip())
                except ValueError:
                    continue
                if 1 <= num <= 80:
                    scored.append((score, num))
            top = [num for _, num in sorted(scored, key=lambda x: (-x[0], x[1]))[:20]]
            if not top:
                continue
            label = str(row.get("model", "")).strip() or f"row{row_idx}"
            rows.append((label, set(top)))
            counts.update(top)
    return counts, rows


def _load_yesterday_actual(date: str) -> set[int]:
    path = FORECAST_ROOT / date / "YESTERDAY_HITS.md"
    if not path.exists():
        return set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if "实际开奖" not in line:
            continue
        payload = line.split(":", 1)[-1]
        nums = [_parse_int(raw) for raw in re.findall(r"\d+", payload)]
        return {n for n in nums if n is not None}
    return set()


def render_cross_model_synthesis(
    date: str,
    items: list[dict],
    sota_20: dict[str, dict | None],
) -> list[str]:
    primary = sota_20.get("mean") or sota_20.get("p_ge8") or {}
    primary_pool = set(primary.get("today_pool") or [])
    yesterday = _load_yesterday_actual(date)

    sources: list[dict] = []
    ag_counts, ag_rows = _load_ranked_rows(
        date, "predictions.csv", prefix="number", label_fields=("model", "quantile")
    )
    if ag_counts:
        sources.append(
            {
                "file": "predictions.csv",
                "label": f"AG rows={len(ag_rows)}",
                "counts": ag_counts,
                "rows": ag_rows,
            }
        )
    sparse_counts, sparse_rows = _load_sparse_top_rows(date)
    if sparse_counts:
        sources.append(
            {
                "file": "sparse_scores.csv",
                "label": f"sparse models={len(sparse_rows)}",
                "counts": sparse_counts,
                "rows": sparse_rows,
            }
        )
    nf_counts, nf_rows = _load_ranked_rows(
        date, "nf_predictions.csv", prefix="num", label_fields=("window", "model")
    )
    if nf_counts:
        sources.append(
            {
                "file": "nf_predictions.csv",
                "label": f"NF models={len(nf_rows)}",
                "counts": nf_counts,
                "rows": nf_rows,
            }
        )
    fm_counts, fm_rows = _load_ranked_rows(
        date,
        "foundation_predictions.csv",
        prefix="num",
        label_fields=("model", "window"),
    )
    if fm_counts:
        sources.append(
            {
                "file": "foundation_predictions.csv",
                "label": f"foundation models={len(fm_rows)}",
                "counts": fm_counts,
                "rows": fm_rows,
            }
        )
    lstm_counts, lstm_rows = _load_ranked_rows(
        date, "lstm_predictions.csv", prefix="num", label_fields=("window", "config")
    )
    if lstm_counts:
        sources.append(
            {
                "file": "lstm_predictions.csv",
                "label": f"LSTM configs={len(lstm_rows)}",
                "counts": lstm_counts,
                "rows": lstm_rows,
            }
        )
    if not sources:
        return []

    top_sets: list[set[int]] = []
    table_rows: list[str] = []
    for src in sources:
        total = max(1, len(src["rows"]))
        top20 = set(_top_numbers(src["counts"], limit=20))
        top_sets.append(top20)
        overlap_primary = len(top20 & primary_pool) if primary_pool else 0
        overlap_yesterday = len(top20 & yesterday) if yesterday else 0
        table_rows.append(
            f"| `{src['file']}` | {src['label']} | {overlap_primary}/20 | "
            f"{overlap_yesterday}/20 | {_fmt_count_leaders(src['counts'], total)} |"
        )

    source_votes: Counter[int] = Counter()
    for top in top_sets:
        source_votes.update(top)
    agreed3 = [
        num
        for num, cnt in sorted(source_votes.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= 3
    ]
    agreed2_in_primary = sorted(
        num for num in primary_pool if source_votes.get(num, 0) >= 2
    )
    copied_nf = [label for label, nums in nf_rows if yesterday and nums == yesterday]
    p10 = primary.get("p_ge10")

    lines = [
        "## 多模型合议与反直觉洞见",
        "",
        "> 汇总当天 `predictions.csv` / `sparse_scores.csv` / `nf_predictions.csv` / "
        "`foundation_predictions.csv` / `lstm_predictions.csv`, 并用 `YESTERDAY_HITS.md` 检查是否只是复读昨日开奖。",
        "",
        "| 信号文件 | 票源 | Top20∩历史靠前池 | Top20∩昨日开奖 | 今日票数前列 |",
        "|---|---:|---:|---:|---|",
    ]
    lines.extend(table_rows)
    lines.append("")
    if agreed3:
        lines.append(f"- **≥3 源同意号码**: {fmt_pool(agreed3)}")
    else:
        lines.append("- **≥3 源同意号码**: —")
    if agreed2_in_primary:
        lines.append(f"- **历史靠前池内且≥2源确认**: {fmt_pool(agreed2_in_primary)}")
    if copied_nf:
        lines.append(
            f"- **反直觉**: NF `{', '.join(copied_nf)}` 与昨日实际 20 号完全相同；这更像 persistence echo, 不应按 20/20 独立新信号加权。"
        )
    lines.append(
        "- **反直觉**: 多模型交集少不是坏事；历史 walk-forward 已显示 AG/NF/sparse 直接补号会伤害部分 tail 指标，所以它们在这里用于复核和风险提示，而不是推翻历史靠前池。"
    )
    if p10 is not None:
        lines.append(
            f"- **≥10 目标**: 历史靠前池的历史 P(≥10)={p10:.1%} 是事后挑选出的样本内数字 "
            f"(任意 20 号池的精确概率为 {hypergeom_tail_ge(ACTION_POOL_SIZE, 10):.2%}); "
            "执行上仍保持 20 号池，扩池只保留为诊断，不把 20 号单池过拟合到 20中20。"
        )
    else:
        lines.append(
            "- **≥10 目标**: 20中20 只能作为优化方向，不能从这些回测中声明可保证；执行上仍保持 20 号池，扩池只保留为诊断。"
        )
    lines.append("")
    return lines


def _summarize_hits(hits: list[int]) -> dict[str, float]:
    if not hits:
        return {"mean": 0.0, "p_ge8": 0.0}
    return {
        "mean": float(mean(hits)),
        "p_ge8": sum(1 for h in hits if h >= 8) / len(hits),
    }


def _autogluon_selector_summary(
    candidates: list[dict],
) -> dict[str, dict[str, float]] | None:
    dated_records: dict[str, dict[str, dict]] = {}
    for item in candidates:
        for day in item.get("days") or []:
            dated_records.setdefault(day.get("date", ""), {})[item["name"]] = day
    common_dates = [
        d
        for d, by_name in sorted(dated_records.items())
        if d
        and len(by_name) == len(candidates)
        and (FORECAST_ROOT / d / "predictions.csv").exists()
    ]
    if not common_dates:
        return None

    hits_by_selector = {"max": [], "min": []}
    for d in common_dates:
        counts = load_autogluon_counts(d)
        if not counts:
            continue
        scored: list[tuple[int, str, int]] = []
        for item in candidates:
            record = dated_records[d][item["name"]]
            score = sum(counts[n] for n in set(record.get("pool", [])))
            scored.append((score, item["name"], int(record.get("hits", 0))))
        hits_by_selector["max"].append(max(scored, key=lambda x: (x[0], x[1]))[2])
        hits_by_selector["min"].append(min(scored, key=lambda x: (x[0], x[1]))[2])

    if not hits_by_selector["max"]:
        return None
    return {name: _summarize_hits(hits) for name, hits in hits_by_selector.items()}


_ZONE_BOUNDS: tuple[tuple[int, int], ...] = (
    (1, 10),
    (11, 20),
    (21, 30),
    (31, 40),
    (41, 50),
    (51, 60),
    (61, 70),
    (71, 80),
)


def _zone_idx(num: int) -> int:
    for i, (lo, hi) in enumerate(_ZONE_BOUNDS):
        if lo <= num <= hi:
            return i
    return -1


def render_zone_breakdown(items: list[dict], target_names: list[str]) -> list[str]:
    """E88: render per-zone counts for selected SOTA pools so the user can
    cross-check against 917500.cn 分区走势 (8-zone trend) charts.
    """
    by_name = {it["name"]: it for it in items}
    rows: list[str] = []
    for n in target_names:
        it = by_name.get(n)
        if not it or not it.get("today_pool"):
            continue
        pool = it["today_pool"]
        zc = Counter(_zone_idx(x) for x in pool)
        cells = [str(zc.get(i, 0)) for i in range(8)]
        chi2 = sum((zc.get(i, 0) - 2.5) ** 2 / 2.5 for i in range(8))
        empty = sum(1 for i in range(8) if zc.get(i, 0) == 0)
        max_z = max(zc.get(i, 0) for i in range(8)) if zc else 0
        rows.append(
            f"| `{n}` | " + " | ".join(cells) + f" | {chi2:.2f} | {empty} | {max_z} |"
        )
    if not rows:
        return []
    out = [
        "### 分区分布对照 (8 区 — 对接 917500.cn 分区走势)",
        "",
        "> 每区目标 ≈ 2.5 (= 20/8). χ² 越低越均衡; 分区均衡只描述号码分布, 不改变命中期望.",
        "> `zone24_*` 已在历史上将均衡度收紧, 详情见 E88 实验.",
        "",
        "| 策略 | 01-10 | 11-20 | 21-30 | 31-40 | 41-50 | 51-60 | 61-70 | 71-80 | χ²(uniform) | 空区 | 最大 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out.extend(rows)
    out.append("")
    return out


def render_autogluon_audit(date: str, items: list[dict]) -> list[str]:
    counts = load_autogluon_counts(date)
    if not counts:
        return []
    top20 = {n for n, _ in counts.most_common(20)}
    candidates = [
        it
        for it in items
        if it["size"] == 20 and is_trackable(it) and it.get("today_pool")
    ]
    if not candidates:
        return []

    rows = []
    for item in candidates:
        pool = set(item["today_pool"])
        rows.append(
            (
                sum(counts[n] for n in pool),
                len(pool & top20),
                item,
            )
        )
    rows.sort(key=lambda row: (-row[0], -row[1], row[2]["name"]))
    selector_summary = _autogluon_selector_summary(candidates)

    lines = [
        "## AutoGluon 不扩池复核",
        "",
        "> 仅使用当天 `predictions.csv` 给已入围 size=20 候选打分；不引入池外号码，不扩大号码池。",
        "",
        "| 策略 | 历史命中率 | P(≥8) | AG票数 | AG Top20交集 |",
        "|---|---:|---:|---:|---:|",
    ]
    for score, overlap, item in rows:
        lines.append(
            f"| `{item['name']}` | {hit_rate(item):.1%} | {item['p_ge8']:.1%} | "
            f"{score} | {overlap} |"
        )
    if selector_summary:
        hi = selector_summary["max"]
        lo = selector_summary["min"]
        lines.extend(
            [
                "",
                f"**反常识结论**: 历史回放中, 直接按 AG 票数最高择优的 size=20 方案 "
                f"mean={hi['mean']:.2f}、P(≥8)={hi['p_ge8']:.1%}; "
                f"按 AG 票数最低择优 mean={lo['mean']:.2f}、P(≥8)={lo['p_ge8']:.1%}。"
                "AG 当前只做不扩池复核, 不直接推翻主推；尾部密度继续保留 `blk3` 作为 P(≥8) 副轨。",
            ]
        )
    lines.append("")
    return lines


def render(date: str, items: list[dict], *args, **kwargs) -> str:
    if len(args) >= 3 or "target_size" in kwargs:
        sota = (
            args[0]
            if args
            else pick_sota(items, target_size=kwargs.get("target_size", 30))
        )
        lines = [f"# 今日 SOTA 推荐 — {date}", ""]
        for metric in ("mean", "p_ge8", "p_ge10", "combined"):
            item = sota.get(metric) if isinstance(sota, dict) else None
            if not item:
                continue
            lines.append(
                f"- {metric}: `{item['name']}` — {fmt_pool(item.get('today_pool'))}"
            )
        lines.append("")
        return "\n".join(lines)

    history = args[0] if args else kwargs.get("history", {})
    lines: list[str] = []
    lines.append(f"# 今日 SOTA 推荐 — {date}")
    lines.append("")
    lines.append(
        "> 来源: `lstm_density_optimizer.json` (E67-E87 walk-forward 回测; "
        f"「历史命中率靠前」只列历史样本 ≥ {MIN_HISTORY_DAYS} 天的策略, 仅为描述性排序)"
    )
    lines.append("> 执行约束: 保持 20 号池；扩池只保留为诊断，不作为今日执行号码池。")
    lines.append("")

    sota_35 = pick_sota(items, size=35)
    sota_32 = pick_sota(items, size=32)
    sota_30 = pick_sota(items, size=30)
    sota_28 = pick_sota(items, size=28)
    sota_25 = pick_sota(items, size=25)
    sota_22 = pick_sota(items, size=22)
    sota_20 = pick_sota(items, size=20, min_days=MIN_HISTORY_DAYS)
    lines.extend(render_cross_model_synthesis(date, items, sota_20))

    TRACK_LABELS = {
        "p_ge8": "密度 P(≥8)",
        "p_ge10": "Jackpot P(≥10)",
        "mean": "命中率 mean",
    }

    # Descriptive list — size=20, admitted by history length (not by hit rate)
    lines.append(
        f"## 历史命中率靠前 (描述性) — size=20, 历史样本 ≥ {MIN_HISTORY_DAYS} 天"
    )
    lines.append("")
    lines.append(
        f"> 号码池约束在20: 只列历史样本 ≥ {MIN_HISTORY_DAYS} 天的策略, "
        "按历史 mean / P(≥8) / P(≥10) 各取最高者."
    )
    lines.append(
        "> 仅为描述性统计: 每号命中概率恒为 25%, 从多个策略里取最大值通常就会高于随机基线 "
        "(选择效应), 不代表优势."
    )
    lines.append("")
    lines.append("| 池大小 | 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    for metric in ("mean", "p_ge8", "p_ge10"):
        s = sota_20.get(metric)
        if not s:
            continue
        density = s["mean"] / s["size"] if s["size"] else 0
        lines.append(
            f"| 20 | **{TRACK_LABELS[metric]}** | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    lines.append(
        f"| 20 | 随机基线 (超几何精确值) | — | — | {0.25 * ACTION_POOL_SIZE:.2f} | 25.0% | "
        f"{hypergeom_tail_ge(ACTION_POOL_SIZE, 8):.1%} | "
        f"{hypergeom_tail_ge(ACTION_POOL_SIZE, 10):.1%} |"
    )
    lines.append("")

    # Today's pool for size=20
    lines.append("### 今日推荐号码池 (size=20)")
    lines.append("")
    shown: set[str] = set()
    s20_main = sota_20.get("mean") or sota_20.get("p_ge8")
    if s20_main:
        lines.append(
            f"**[size=20 历史命中率最高 (描述性)]** `{s20_main['name']}` ({s20_main['size']}号):"
        )
        lines.append(f"> {fmt_pool(s20_main['today_pool'])}")
        shown.add(s20_main["name"])
        lines.append("")
    for metric in ("p_ge8", "p_ge10"):
        s = sota_20.get(metric)
        if s and s["name"] not in shown:
            lines.append(
                f"**[size=20 {TRACK_LABELS[metric]}]** `{s['name']}` ({s['size']}号):"
            )
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            shown.add(s["name"])
            lines.append("")

    # E88: 分区分布对照 — covers the size=20 SOTA winners and zone24_* pairs.
    _zone_targets: list[str] = []
    for metric in ("mean", "p_ge8", "p_ge10"):
        s = sota_20.get(metric)
        if s and s["name"] not in _zone_targets:
            _zone_targets.append(s["name"])
            base = (
                s["name"][len("zone24_") :]
                if s["name"].startswith("zone24_")
                else f"zone24_{s['name']}"
            )
            if base and base not in _zone_targets:
                _zone_targets.append(base)
    lines.extend(render_zone_breakdown(items, _zone_targets))

    # E83 Meta-selector subtrack — adaptive picks beat any individual strategy
    # on density (mean) and P(≥8) by re-ranking candidates daily based on
    # rolling 7-day performance. Strict walk-forward, no lookahead.
    meta_items = [
        it
        for it in items
        if it["name"].startswith(("meta_", "meta2_"))
        and it["n_days"] >= 10
        and it.get("today_pool")
    ]
    if meta_items:
        lines.append("## ★★★★ E83/E87 自适应 Meta-Selector (动态选择今日最优策略)")
        lines.append("")
        lines.append(
            "> 每日基于过去窗口内的实际命中, 在 size=20 候选族中挑选或加权融合最近表现最佳的池 — 严格 walk-forward 无前瞻. "
        )
        lines.append(
            "> E87 二阶 meta 在已过 30% 密度阈值的 SOTA 池上再投票, 用于提升 mean 或 P(≥8) 密度."
        )
        lines.append("")
        lines.append(
            "| 池大小 | 策略 | n | mean | 命中率 | P(≥7) | P(≥8) | P(≥9) | P(≥10) |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for it in sorted(
            meta_items, key=lambda x: (x["size"], -x["p_ge8"], -x["mean"])
        ):
            density = it["mean"] / it["size"] if it["size"] else 0
            lines.append(
                f"| {it['size']} | `{it['name']}` | {it['n_days']} | {it['mean']:.2f} | "
                f"{density:.1%} | {it.get('p_ge7', 0):.1%} | {it['p_ge8']:.1%} | "
                f"{it.get('p_ge9', 0):.1%} | {it['p_ge10']:.1%} |"
            )
        lines.append("")
        # Show today's strongest meta pool for size=20.
        meta20 = [it for it in meta_items if it["size"] == 20]
        if meta20:
            best_meta20 = max(
                meta20, key=lambda x: (x["mean"], x["p_ge8"], x["p_ge10"])
            )
            lines.append(
                f"**[今日推荐 — Meta-Selector size=20]** `{best_meta20['name']}` (20号):"
            )
            lines.append(f"> {fmt_pool(best_meta20['today_pool'])}")
            shown.add(best_meta20["name"])
            lines.append("")

    lines.extend(render_autogluon_audit(date, items))

    # E94 multi-pool subtrack — surface cross-strategy aggregation winners.
    # `multi_majority_K3_of_M7` is a new size=30-class SOTA; `meta3_K*` is
    # a daily picker that competes with size=35 E79 for jackpot tail.
    multi_items = [
        it
        for it in items
        if it["name"].startswith(("multi_majority_", "meta3_"))
        and it["n_days"] >= 10
        and it.get("today_pool")
    ]
    if multi_items:
        lines.append("## E94 跨策略多池聚合子轨 (Majority vote / Meta-of-strategies)")
        lines.append("")
        lines.append("> 7 个 SOTA 单池 (E72/E77/E78/E79/E88/E92/E93) 跨策略聚合: ")
        lines.append("> (1) `multi_majority_K_of_M7` — 至少 K 个池都包含的号码; ")
        lines.append("> (2) `meta3_*` — 每日按近 K 天表现 pick 最佳单池. ")
        lines.append(
            "> E152 复核: `multi_majority_K3_of_M7` 实测 P(≥10)=19.6%, 同 size 随机 19.4%, 没有优势 (旧文 31.2% 已撤回)."
        )
        lines.append("")
        by_size: dict[int, list[dict]] = {}
        for it in multi_items:
            by_size.setdefault(it["size"], []).append(it)
        lines.append("| 池大小 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for sz in sorted(by_size):
            ranked = sorted(by_size[sz], key=lambda x: (-x["p_ge10"], -x["mean"]))
            for it in ranked:
                density = it["mean"] / it["size"] if it["size"] else 0
                lines.append(
                    f"| {sz} | `{it['name']}` | {it['n_days']} | {it['mean']:.2f} | "
                    f"{density:.1%} | {it['p_ge8']:.1%} | {it['p_ge10']:.1%} |"
                )
        lines.append("")
        for sz in sorted(by_size):
            if sz != ACTION_POOL_SIZE:
                continue
            best = max(by_size[sz], key=lambda x: (x["p_ge10"], x["mean"]))
            if best["name"] not in shown:
                lines.append(
                    f"**[size={sz} 多池聚合 P(≥10) jackpot]** `{best['name']}` ({best['size']}号):"
                )
                lines.append(f"> {fmt_pool(best['today_pool'])}")
                shown.add(best["name"])
                lines.append("")

    # E92 score-blend subtrack — surface the new size=22 jackpot-tail winner even
    # though its hit-rate (≈29%) is just under the global tracking threshold.
    # The breakthrough is the **z-normalised LSTM-sel-staple ranking** (no cold/
    # overdue supplement, just pure score-rank with optional E80 blacklist).
    # Empirically NF/sparse signals don't add value in the blend (control
    # `blend_blk3_lstm_only_22` strict-Pareto-dominates `blend_blk3_lstm_nf_22`).
    blend_items = [
        it
        for it in items
        if it["name"].startswith("blend_")
        and it["n_days"] >= 10
        and it.get("today_pool")
    ]
    if blend_items:
        lines.append(
            "## E92 连续分数融合子轨 (z-normalised score-rank, 新 size=22 jackpot)"
        )
        lines.append("")
        lines.append(
            "> LSTM selectivity-staple 经 z-normalize 后与可选的 NHITS / PatchTST / NPTS / AG 加权求和, top-K 取池. "
        )
        lines.append(
            "> 执行层仍以 size=20 为上限；size>20 的 jackpot tail 仅作诊断参考。"
        )
        lines.append("")
        by_size: dict[int, list[dict]] = {}
        for it in blend_items:
            by_size.setdefault(it["size"], []).append(it)
        lines.append("| 池大小 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for sz in sorted(by_size):
            ranked = sorted(
                by_size[sz], key=lambda x: (-x["p_ge10"], -x["p_ge8"], -x["mean"])
            )
            for it in ranked:
                density = it["mean"] / it["size"] if it["size"] else 0
                lines.append(
                    f"| {sz} | `{it['name']}` | {it['n_days']} | {it['mean']:.2f} | "
                    f"{density:.1%} | {it['p_ge8']:.1%} | {it['p_ge10']:.1%} |"
                )
        lines.append("")
        # Today's pool for the strict Pareto-dominator at each size
        for sz in sorted(by_size):
            if sz != ACTION_POOL_SIZE:
                continue
            best = max(by_size[sz], key=lambda x: (x["p_ge10"], x["p_ge8"], x["mean"]))
            if best["name"] not in shown:
                lines.append(
                    f"**[size={sz} 分数融合 P(≥10) jackpot]** `{best['name']}` ({best['size']}号):"
                )
                lines.append(f"> {fmt_pool(best['today_pool'])}")
                shown.add(best["name"])
                lines.append("")

    # E82 AG-fusion subtrack — surface AG-LSTM strategies even if they don't
    # win on raw mean. They use AutoGluon WeightedEnsemble as an uncorrelated
    # second signal (LSTM ∩ AG ≈ 5/20 in top-20), broadening tail coverage.
    ag_items = [
        it
        for it in items
        if it["name"].startswith(("ag_lstm_", "ag_blk"))
        and it["n_days"] >= 10
        and it.get("today_pool")
    ]
    if ag_items:
        lines.append("## E82 AG×LSTM 融合子轨 (AutoGluon WeightedEnsemble 加成)")
        lines.append("")
        lines.append("> 三种融合: (1) `beta` 乘性加权 LSTM-selectivity-staple; ")
        lines.append(
            "> (2) `core+ag_supp` 用 AG top-K 做补充; (3) `blk+ag_supp` E80 黑名单 + AG 补充. "
        )
        lines.append("> 同样 walk-forward, 无前瞻.")
        lines.append("")
        # 按尺寸分组, 每组按 P(≥8) → mean → P(≥7) 排序, 各取前 3
        by_size: dict[int, list[dict]] = {}
        for it in ag_items:
            by_size.setdefault(it["size"], []).append(it)
        lines.append("| 池大小 | 策略 | n | mean | 命中率 | P(≥7) | P(≥8) | P(≥10) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for sz in sorted(by_size):
            ranked = sorted(
                by_size[sz],
                key=lambda x: (-x["p_ge8"], -x["mean"], -x.get("p_ge7", 0.0)),
            )
            for it in ranked[:3]:
                density = it["mean"] / it["size"] if it["size"] else 0
                lines.append(
                    f"| {sz} | `{it['name']}` | {it['n_days']} | {it['mean']:.2f} | "
                    f"{density:.1%} | {it.get('p_ge7', 0):.1%} | {it['p_ge8']:.1%} | {it['p_ge10']:.1%} |"
                )
        lines.append("")
        # Best AG fusion per size: show today's pool
        for sz in sorted(by_size):
            if sz != ACTION_POOL_SIZE:
                continue
            best = max(by_size[sz], key=lambda x: (x["p_ge8"], x["mean"]))
            if best["name"] not in shown:
                lines.append(
                    f"**[size={sz} AG融合 P(≥8)]** `{best['name']}` ({best['size']}号):"
                )
                lines.append(f"> {fmt_pool(best['today_pool'])}")
                shown.add(best["name"])
                lines.append("")

    # size=32/35 追求更多绝对命中数
    ref_rows: list[str] = []
    for sz, sota in ((32, sota_32), (35, sota_35)):
        s = sota.get("mean") or sota.get("p_ge8")
        if not s:
            continue
        density = s["mean"] / s["size"] if s["size"] else 0
        ref_rows.append(
            f"| {sz} | {TRACK_LABELS['mean']} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    if ref_rows:
        lines.append("## 参考: 追求更多绝对命中数 size=32/35")
        lines.append("")
        lines.append("| 池大小 | 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
        lines.extend(ref_rows)
        lines.append("")
    # size=28/30 reference
    ref_rows = []
    for sz, sota in ((28, sota_28), (30, sota_30)):
        for metric in ("p_ge8", "p_ge10", "mean"):
            s = sota.get(metric)
            if not s:
                continue
            ref_rows.append(
                f"| {sz} | {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
                f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
            )
    if ref_rows:
        lines.append("## 参考: size=28/30 SOTA")
        lines.append("")
        lines.append("| 池大小 | 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
        lines.append("|---:|---|---|---:|---:|---:|---:|")
        lines.extend(ref_rows)
        lines.append("")

    # size=25 reference (E75)
    ref_rows = []
    for metric in ("p_ge8", "p_ge10", "mean"):
        s = sota_25.get(metric)
        if not s:
            continue
        ref_rows.append(
            f"| {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    if ref_rows:
        lines.append("## 参考: size=25 SOTA (E75)")
        lines.append("")
        lines.append("| 用途 | 策略 | n | mean | P(≥8) | P(≥10) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        lines.extend(ref_rows)
        lines.append("")

    # Compact SOTA for size=22 (size=20 is primary above)
    ref_rows = []
    for metric in ("p_ge8", "p_ge10", "mean"):
        s = sota_22.get(metric)
        if not s:
            continue
        density = s["mean"] / s["size"] if s["size"] else 0
        ref_rows.append(
            f"| {TRACK_LABELS[metric]} | `{s['name']}` | {s['n_days']} | "
            f"{s['mean']:.2f} | {density:.1%} | {s['p_ge8']:.1%} | {s['p_ge10']:.1%} |"
        )
    if ref_rows:
        lines.append("## 参考: size=22 SOTA")
        lines.append("")
        lines.append("| 用途 | 策略 | n | mean | 命中率 | P(≥8) | P(≥10) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        lines.extend(ref_rows)
        lines.append("")

    # E80 today's pools — show blacklist-filtered pools where the strategy is now a SOTA winner.
    blk_winners: list[tuple[int, str, dict]] = []
    seen_names: set[str] = set()
    for sz, sota in (
        (22, sota_22),
        (20, sota_20),
        (25, sota_25),
        (28, sota_28),
        (30, sota_30),
        (32, sota_32),
        (35, sota_35),
    ):
        for metric in ("p_ge10", "p_ge8", "mean"):
            s = sota.get(metric)
            if (
                sz == ACTION_POOL_SIZE
                and s
                and s["name"].startswith("lstm_blk")
                and s["name"] not in seen_names
            ):
                blk_winners.append((sz, metric, s))
                seen_names.add(s["name"])
    if blk_winners:
        lines.append("### E80 今日号码池 (剔除负 edge 常客)")
        lines.append("")
        lines.append(
            '> E80 在 E79 selectivity+staple_penalty 之上, 硬剔除 `persistence × max(0, baseline − hit_rate)` 排名最高的若干号码 — 即"天天上榜但实测命中率低于 25% 随机基线"的常客 (例: 19/22/23/47/70). 数据严格 walk-forward, 无前瞻.'
        )
        lines.append("")
        for sz, metric, s in blk_winners:
            lines.append(
                f"**[size={sz} {TRACK_LABELS[metric]} — E80 hard blacklist]** `{s['name']}` ({s['size']}号):"
            )
            lines.append(f"> {fmt_pool(s['today_pool'])}")
            lines.append("")

    # Full leaderboard per size
    for sz in SIZE_GROUPS:
        cands = sorted(
            (it for it in items if it["size"] == sz and is_trackable(it)),
            key=lambda x: (-hit_rate(x), -(x["p_ge8"] + x["p_ge10"])),
        )
        if not cands:
            continue
        lines.append(f"## Top 10 排行 (size={sz})")
        lines.append("")
        lines.append("| # | 策略 | n | mean | P(≥7) | P(≥8) | P(≥9) | P(≥10) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for i, c in enumerate(cands[:10], 1):
            lines.append(
                f"| {i} | `{c['name']}` | {c['n_days']} | {c['mean']:.2f} | "
                f"{c['p_ge7']:.1%} | {c['p_ge8']:.1%} | {c['p_ge9']:.1%} | {c['p_ge10']:.1%} |"
            )
        lines.append("")

    # History (last 7 days)
    trackable_names = {it["name"] for it in items if is_trackable(it)}
    days = [
        d
        for d in sorted(history.get("days", {}))
        if any(
            (entry.get("name") in trackable_names)
            for entry in history["days"].get(d, {}).values()
            if isinstance(entry, dict)
        )
    ][-7:]
    if len(days) >= 2:
        lines.append("## SOTA 历史 (最近 7 天)")
        lines.append("")
        lines.append("| 日期 | 均值 SOTA | P(≥8) SOTA | P(≥10) SOTA |")
        lines.append("|---|---|---|---|")
        for d in days:
            entry = history["days"].get(d, {})
            mn = entry.get("mean", {}).get("name", "—")
            p8 = entry.get("p_ge8", {}).get("name", "—")
            p10 = entry.get("p_ge10", {}).get("name", "—")
            lines.append(f"| {d} | {mn} | {p8} | {p10} |")
        lines.append("")

    lines.append("## 说明")
    lines.append("")
    lines.append(
        "- 数据来源: `lstm_density_optimizer.json` (E67-E87 walk-forward 回测, 无前瞻)"
    )
    lines.append(
        f"- 入选规则: 「历史命中率靠前」列表只收历史样本 ≥ {MIN_HISTORY_DAYS} 天的策略, 不按命中率筛选; "
        f"参考表 / 排行榜 / AG 复核仍沿用旧的命中率门槛 (>{MIN_TRACKED_HIT_RATE:.0%}), 无策略达到时不显示"
    )
    lines.append("- P(≥k) = 该策略历史命中数 ≥k 的天数比例")
    lines.append("- 三轨 SOTA 分别优化不同目标, 按实际需求选用")
    lines.append("")

    return "\n".join(lines) + "\n"


def run(date: str, write: bool = False) -> str:
    items = gather_strategies(date)
    sota_20 = pick_sota(items, size=20, min_days=MIN_HISTORY_DAYS)
    history = (
        update_history(date, sota_20)
        if write
        else _load_json(SOTA_HISTORY_PATH) or {"days": {}}
    )
    md = render(date, items, history)

    if write:
        date_dir = FORECAST_ROOT / date
        out_md = date_dir / "DAILY_SOTA.md"
        out_json = date_dir / "daily_sota.json"
        out_md.write_text(md, encoding="utf-8")
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "min_tracked_hit_rate": MIN_TRACKED_HIT_RATE,
                    "min_history_days": MIN_HISTORY_DAYS,
                    "sota_20": {
                        metric: {
                            "name": s["name"],
                            "mean": s["mean"],
                            "p_ge8": s["p_ge8"],
                            "p_ge10": s["p_ge10"],
                            "today_pool": s["today_pool"],
                        }
                        for metric, s in sota_20.items()
                        if s
                    },
                    "n_strategies": len(items),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_md}")
        print(f"Wrote: {out_json}")
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write)
    if not args.write:
        print(out[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
