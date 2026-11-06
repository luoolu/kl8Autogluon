"""E57 每日多池 vote 推荐 — 集成到 run_daily.py

输入: Forecasted/kl8/<target_date>/lstm_density_optimizer.json
输出:
  Forecasted/kl8/<target_date>/e57_multipool_recommendation.json
  Forecasted/kl8/<target_date>/E57_MULTIPOOL.md

产出 3 套号码:
  1. 主轨稳态  (size=20, 5 跨家族 vote, 89% 不崩盘)
  2. 主轨增益  (size=20, anti-overfit 优化版, mean 5.44)
  3. 大注上限  (size=25, top-5 池 vote, mean 6.50)

用法:
  python Tools/e57_multipool_daily.py --date 2026-05-14 [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from e57_multipool_vote_backtest import (  # noqa: E402
    load_optimizer, daily_pools, vote_pick,
    filter_consensus, filter_freshness, hits, load_truth,
)


def apply_freshness(picked: list[int], truth_history: list[list[int]],
                    all_candidates: list[int], window: int = 10, max_count: int = 4,
                    max_yesterday_overlap: int = 4) -> list[int]:
    """通用 freshness 过滤:
    1. 剔除最近 window 期出现 > max_count 次的号码
    2. 限制与昨天开奖的重叠不超过 max_yesterday_overlap 个
    用冷号补位."""
    from collections import Counter
    result = filter_freshness(picked, truth_history, window, max_count, replacement_pool=all_candidates)
    # 额外: 限制与昨天开奖重叠
    if truth_history:
        yesterday = set(truth_history[-1])
        overlap = [n for n in result if n in yesterday]
        if len(overlap) > max_yesterday_overlap:
            # 保留 max_yesterday_overlap 个重叠(按号码顺序), 剔除其余
            to_remove = set(overlap[max_yesterday_overlap:])
            keep = [n for n in result if n not in to_remove]
            # 补位: 从 all_candidates 中选不在 keep 且不在 yesterday 的冷号
            candidates = [n for n in all_candidates if n not in set(keep) and n not in yesterday]
            # 按历史频率排序(越冷越优先)
            freq = Counter()
            for nums in truth_history[-window:]:
                freq.update(nums)
            candidates.sort(key=lambda n: (freq[n], n))
            while len(keep) < len(result) and candidates:
                keep.append(candidates.pop(0))
            result = sorted(keep)
    return result


def pick_5xfam(pools: list[dict], size: int, truth_history: list[list[int]]) -> tuple[list[int], list[str]]:
    """5 跨家族 vote: 每家族 top-2 池 (去重) + freshness."""
    chosen = []
    for fam in ("sel_prod", "vote", "recency"):
        fp = [p for p in pools if p["family"] == fam]
        # 去重: 跳过与已选池 jaccard > 0.8 的
        deduped = []
        for p in fp:
            ps = set(p["pool"])
            if any(len(ps & set(q["pool"])) / len(ps | set(q["pool"])) > 0.8 for q in deduped):
                continue
            deduped.append(p)
            if len(deduped) >= 2:
                break
        chosen.extend(deduped)
    picked, _ = vote_pick([p["pool"] for p in chosen], size)
    all_candidates = sorted({n for p in pools for n in p["pool"]})
    picked = apply_freshness(picked, truth_history, all_candidates)
    return picked, [p["name"] for p in chosen]


def pick_anti_overfit(pools: list[dict], size: int,
                      truth_history: list[list[int]],
                      *, min_share=0.5, fresh_window=10, fresh_max=4,
                      spread_threshold=0.15) -> tuple[list[int], dict]:
    """3 跨家族 + 优化后 anti-overfit (size=20 主推)."""
    chosen = []
    for fam in ("sel_prod", "vote", "recency"):
        fp = [p for p in pools if p["family"] == fam]
        chosen.extend(fp[:1])
    if not chosen:
        return [], {"error": "no family pools"}
    nums_list = [p["pool"] for p in chosen]
    primary, dbg = vote_pick(nums_list, size)
    spread = dbg["spread_jaccard_all"]
    consensus = filter_consensus(nums_list, min_share=min_share, size=size)
    union_repl = sorted({n for nums in nums_list for n in nums})
    fresh = filter_freshness(consensus, truth_history[-fresh_window:],
                             fresh_window, fresh_max, replacement_pool=union_repl)
    sel_prod = [p for p in pools if p["family"] == "sel_prod"]
    all_candidates = sorted({n for p in pools for n in p["pool"]})
    if spread < spread_threshold and sel_prod:
        final = apply_freshness(sorted(sel_prod[0]["pool"]), truth_history, all_candidates)
        degraded = True
    else:
        final = apply_freshness(sorted(fresh), truth_history, all_candidates)
        degraded = False
    return final, {
        "spread": spread,
        "degraded": degraded,
        "pool_names": [p["name"] for p in chosen],
        "primary_picked": primary,
        "consensus_picked": consensus,
        "fresh_picked": fresh,
    }


def pick_top5_vote(pools: list[dict], size: int, truth_history: list[list[int]]) -> tuple[list[int], list[str]]:
    """top-5 池 by mean (size=25 大注首选) + freshness."""
    chosen = pools[:5]
    picked, _ = vote_pick([p["pool"] for p in chosen], size)
    all_candidates = sorted({n for p in pools for n in p["pool"]})
    picked = apply_freshness(picked, truth_history, all_candidates)
    return picked, [p["name"] for p in chosen]


def render_md(out: dict, target_date: str) -> str:
    lines = []
    lines.append(f"# E57 多池 Vote 每日推荐 — {target_date}")
    lines.append("")
    lines.append("基于 18 天回测的 3 套号码方案。详细原理见 `experiments/e57_results/E57_REPORT.md`。")
    lines.append("")
    lines.append("## 总览")
    lines.append("")
    lines.append("| 方案 | size | 随机期望 | 适合场景 |")
    lines.append("|------|------|---------|---------|")
    lines.append("| **稳态主轨** (5 跨家族 vote) | 20 | 5.00 | 单票 |")
    lines.append("| **增益主轨** (anti-overfit) | 20 | 5.00 | 单票 |")
    lines.append("| **大注上限** (top-5 池 vote) | 25 | 6.25 | 更大的池 |")
    lines.append("")
    lines.append("> E152: 旧表的 18 天均值 (5.33/5.44/6.50) 已删除。162 份快照实测 5.04/4.99/6.57, 与随机一致。")
    lines.append("")

    for key, title in [
        ("steady_20", "## 1. 稳态主轨 (size=20)"),
        ("anti_overfit_20", "## 2. 增益主轨 (size=20)"),
        ("top5_25", "## 3. 大注上限 (size=25)"),
    ]:
        info = out.get(key, {})
        if not info:
            continue
        lines.append(title)
        lines.append("")
        nums = info.get("picked", [])
        nums_str = ", ".join(f"{n:>2}" for n in nums)
        lines.append(f"**号码**: `{nums_str}`")
        lines.append(f"**池数量**: {len(info.get('pool_names', []))}")
        if info.get('pool_names'):
            lines.append("**用到的池**:")
            for n in info['pool_names']:
                lines.append(f"  - `{n}`")
        if "spread" in info:
            lines.append(f"**spread (jaccard)**: {info['spread']:.3f}")
        if info.get("degraded"):
            lines.append("⚠️ **已降级**: 池间共识过低 (spread < 0.15), 已切换到 sel_prod 单池兜底")
        lines.append("")

    return "\n".join(lines)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="target_date YYYY-MM-DD")
    ap.add_argument("--truth-csv", default="Data/kl8_data.csv")
    ap.add_argument("--write", action="store_true", help="写入 Forecasted/kl8/<date>/")
    return ap.parse_args()


def main():
    args = parse_args()
    target_date = args.date
    opt = load_optimizer(target_date)
    if opt is None:
        print(f"[E57] {target_date} 缺 lstm_density_optimizer.json, 跳过")
        return

    truth = load_truth(ROOT / args.truth_csv)
    truth_dates = sorted(truth.keys())
    truth_history = [truth[d] for d in truth_dates if d < target_date]

    output = {"date": target_date, "schemes": {}}

    # 1. 稳态主轨
    pools20 = daily_pools(opt, size=20)
    if pools20:
        picked, pool_names = pick_5xfam(pools20, size=20, truth_history=truth_history)
        output["steady_20"] = {"picked": picked, "pool_names": pool_names}

    # 2. 增益主轨 (anti-overfit)
    if pools20:
        picked, info = pick_anti_overfit(pools20, size=20, truth_history=truth_history)
        info["picked"] = picked
        output["anti_overfit_20"] = info

    # 3. 大注上限
    pools25 = daily_pools(opt, size=25)
    if pools25:
        picked, pool_names = pick_top5_vote(pools25, size=25, truth_history=truth_history)
        output["top5_25"] = {"picked": picked, "pool_names": pool_names}
    else:
        print(f"[E57] {target_date} size=25 池数据不足, 大注上限跳过")

    md = render_md(output, target_date)

    if args.write:
        out_dir = ROOT / "Forecasted/kl8" / target_date
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "e57_multipool_recommendation.json"
        md_path = out_dir / "E57_MULTIPOOL.md"
        json_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str))
        md_path.write_text(md)
        print(f"saved: {json_path}")
        print(f"saved: {md_path}")

        # 回顾昨天推荐 → 追加到今天的 YESTERDAY_HITS.md
        append_yesterday_e57_hits(target_date, truth, out_dir)
    else:
        print(md)


def append_yesterday_e57_hits(target_date: str, truth_by_date: dict, out_dir: Path):
    """读取昨天的 e57 推荐 json, 对比昨天开奖, 追加到今天的 YESTERDAY_HITS.md."""
    from datetime import datetime, timedelta
    yesterday = (datetime.strptime(target_date, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    rec_path = ROOT / "Forecasted/kl8" / yesterday / "e57_multipool_recommendation.json"
    if not rec_path.exists():
        return
    rec = json.loads(rec_path.read_text())
    truth = truth_by_date.get(yesterday)
    if not truth:
        return
    truth_set = set(truth)

    schemes = [
        ("稳态主轨 (5 跨家族 vote)", "steady_20"),
        ("增益主轨 (anti-overfit)", "anti_overfit_20"),
        ("大注上限 (top-5 池 vote)", "top5_25"),
    ]

    lines = [
        "",
        "---",
        "",
        f"## E57 多池 Vote 推荐命中回顾 — {yesterday}",
        "",
        f"**开奖号**: {', '.join(str(n) for n in truth)}",
        "",
        "| 方案 | size | 命中数 | 命中率 | vs基线 | 命中号码 |",
        "|------|------|--------|--------|--------|---------|",
    ]

    for label, key in schemes:
        info = rec.get(key, {})
        picked = info.get("picked", [])
        if not picked:
            continue
        hit = sorted(set(picked) & truth_set)
        size = len(picked)
        rate = len(hit) / size * 100 if size else 0
        baseline = 25.0
        delta = rate - baseline
        fire = " 🔥" if delta >= 10 else ""
        bold = "**" if len(hit) >= 7 else ""
        hit_str = ", ".join(str(n) for n in hit)
        lines.append(
            f"| {bold}{label}{bold} | {size} | {bold}{len(hit)}{bold} | "
            f"{bold}{rate:.1f}%{bold} | {bold}{delta:+.1f}pp{bold}{fire} | {hit_str} |"
        )

    lines.append("")

    hits_md = out_dir / "YESTERDAY_HITS.md"
    # 防止重复追加
    marker = f"## E57 多池 Vote 推荐命中回顾 — {yesterday}"
    if hits_md.exists():
        existing = hits_md.read_text()
        if marker in existing:
            return  # 已追加过
        with hits_md.open("a") as f:
            f.write("\n".join(lines))
        print(f"appended E57 hits to: {hits_md}")
    else:
        with hits_md.open("w") as f:
            f.write(f"# 昨日命中回顾 — {target_date}\n")
            f.write("\n".join(lines))
        print(f"created: {hits_md}")


if __name__ == "__main__":
    main()
