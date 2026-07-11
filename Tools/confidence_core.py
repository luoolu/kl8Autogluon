#!/usr/bin/env python3
"""E116 — 最高置信号核 (kl8, 描述性诚实看板).

用户 2026-07-07 (Part 2): 从每天的 ALL_METHODS_PREDICTIONS 找出最高置信度号码,
依据日间变化 / 命中规律 / 号码频率 / 彩票规律 (今天≠昨天、非全热非全冷、20 号曲线
与昨天不同、成对/常缺、不重复历史开奖等)。

诚实数学 (E106/E108/E109/E111/E116, 号码 i.i.d. Bernoulli(0.25)):
- "70+ 命中率的最高置信号" 事前不可兑现: 逐号命中率恒为 25%。E116 175 天无泄漏
  实测, 全方法投票 top-k 经每条规律过滤后命中率 CI 全部覆盖 25% (最强 drop_yesterday
  k=5 仅 27.1% 不显著), 没有任何过滤器 CI 下界 > 25%。
- 因此本看板是**选号参考的排序 / 缩池工具**: 给出全方法投票最多、且不与昨日重复的
  号 (drop_yesterday, E116 微弱正向方向), 附每号票数 + 冷热 + 遗漏, 便于用户从中
  组小票; 不承诺 >25% 命中率。缩小候选池会**提高观测到高命中率的方差** (见
  HIGH_DENSITY_POOLS.md), 但不改变期望。

输出: Forecasted/kl8/<date>/CONFIDENCE_CORE.md + confidence_core.json。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from math import comb
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

N_UNIVERSE = 80
N_DRAWN = 20
BASELINE = 0.25
DEFAULT_K = 10  # size of the confidence core
HOTCOLD_LOOKBACK = 30  # trailing draws for hot/cold/overdue context
# E116: no-leakage empirical hit rate of the drop_yesterday top-k core (descriptive)
EMPIRICAL_RATE = {5: 0.2709, 8: 0.2664, 10: 0.2634}
EMPIRICAL_CI = {5: (0.2425, 0.3013), 8: (0.2439, 0.2902), 10: (0.2433, 0.2846)}


# ---------------------------------------------------------------------------
# Data loading (issue-axis dedup, E95)
# ---------------------------------------------------------------------------
def load_draws(data_csv: Path = DATA_CSV) -> dict[str, frozenset[int]]:
    """date -> frozenset of the 20 drawn numbers (issue axis, E95)."""
    df = pd.read_csv(data_csv).sort_values("issue").drop_duplicates("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    return {
        str(r["date"]): frozenset(int(r[c]) for c in cols) for _, r in df.iterrows()
    }


def load_today_votes(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Counter:
    """当日 ALL_METHODS_PREDICTIONS.json 全方法号码票数 (早晨产出, 无泄漏)。"""
    f = forecast_dir / target_date / "ALL_METHODS_PREDICTIONS.json"
    votes: Counter = Counter()
    if not f.exists():
        return votes
    for p in json.load(open(f)).get("predictions", []):
        for x in p.get("numbers", []):
            try:
                v = int(round(float(x)))
            except (ValueError, TypeError):
                continue
            if 1 <= v <= N_UNIVERSE:
                votes[v] += 1
    return votes


def prior_dates(draws: dict[str, frozenset[int]], target_date: str) -> list[str]:
    """All draw dates strictly before ``target_date`` (ascending, no leakage)."""
    return sorted(d for d in draws if d < target_date)


def yesterday_numbers(
    draws: dict[str, frozenset[int]], target_date: str
) -> frozenset[int]:
    prev = prior_dates(draws, target_date)
    return draws[prev[-1]] if prev else frozenset()


def hot_cold_counts(
    draws: dict[str, frozenset[int]], target_date: str, lookback: int = HOTCOLD_LOOKBACK
) -> Counter:
    """Per-number appearance count over the last ``lookback`` prior draws."""
    prev = prior_dates(draws, target_date)[-lookback:]
    c: Counter = Counter()
    for d in prev:
        for n in draws[d]:
            c[n] += 1
    return c


def overdue_gaps(
    draws: dict[str, frozenset[int]], target_date: str
) -> dict[int, int | None]:
    """Draws since each number last appeared (None if never in history)."""
    prev = prior_dates(draws, target_date)
    gap: dict[int, int | None] = {n: None for n in range(1, N_UNIVERSE + 1)}
    for offset, d in enumerate(reversed(prev)):
        for n in draws[d]:
            if gap[n] is None:
                gap[n] = offset
    return gap


# ---------------------------------------------------------------------------
# Core selection (drop_yesterday over all-method votes) — no leakage
# ---------------------------------------------------------------------------
def vote_rank(votes: Counter, exclude: frozenset[int] = frozenset()) -> list[int]:
    """Numbers ranked by vote count desc (ties: low number), minus ``exclude``."""
    return [
        n
        for n in sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))
        if n not in exclude
    ]


def build_core(
    votes: Counter,
    yesterday: frozenset[int],
    hotcold: Counter,
    gaps: dict[int, int | None],
    k: int = DEFAULT_K,
) -> dict:
    """The size-``k`` confidence core: top votes, excluding yesterday's numbers.

    Deterministic & reproducible. Per-number probability stays 25%; this is a
    ranking/trimming aid, not an edge."""
    ranked = vote_rank(votes, exclude=yesterday)
    if len(ranked) < k:  # degenerate fallback (never in practice: 80 - 20 = 60 left)
        ranked = vote_rank(votes)
    core = ranked[:k]
    max_vote = max(votes.values()) if votes else 0
    rows = [
        {
            "number": n,
            "votes": votes.get(n, 0),
            "vote_pct": round(votes.get(n, 0) / max_vote, 3) if max_vote else 0.0,
            "recent_count": hotcold.get(n, 0),
            "temp": _temp_label(hotcold.get(n, 0), hotcold),
            "gap": gaps.get(n),
        }
        for n in core
    ]
    return {
        "k": k,
        "core": core,
        "rows": rows,
        "dropped_yesterday": sorted(yesterday),
        "empirical_rate": EMPIRICAL_RATE.get(k),
        "empirical_ci": EMPIRICAL_CI.get(k),
        "per_number_prob": BASELINE,
    }


def _temp_label(count: int, hotcold: Counter) -> str:
    """'热/温/冷' band relative to this window's distribution (descriptive)."""
    if not hotcold:
        return "—"
    vals = sorted(hotcold.get(n, 0) for n in range(1, N_UNIVERSE + 1))
    hot_cut = vals[int(len(vals) * 0.8)]
    cold_cut = vals[int(len(vals) * 0.2)]
    if count == 0:
        return "冷(未出)"
    if count >= max(hot_cut, 1):
        return "热"
    if count <= cold_cut:
        return "冷"
    return "温"


def p_all_k_null(k: int) -> float:
    """P(a fixed k numbers ALL drawn) = C(20,k)/C(80,k) — the 'lock all' null."""
    return comb(N_DRAWN, k) / comb(N_UNIVERSE, k)


# ---------------------------------------------------------------------------
# 彩票规律体检 (descriptive — none of these buys edge, E116 Part 2)
# ---------------------------------------------------------------------------
PAIR_LOOKBACK = 175  # trailing draws for pair co-occurrence context


def top_pairs_in_core(
    draws: dict[str, frozenset[int]],
    target_date: str,
    core: list[int],
    lookback: int = PAIR_LOOKBACK,
    top_n: int = 3,
) -> list[dict]:
    """核内号码对的历史共现次数 (近 ``lookback`` 期, 描述性).

    E68/E69: 共现 lift ≤ 1.21 无前向 edge; 这里只回答用户 '哪些号容易成对出现'
    的观察需求, 不作为加成依据。"""
    prev = prior_dates(draws, target_date)[-lookback:]
    if not prev or len(core) < 2:
        return []
    pairs: Counter = Counter()
    core_set = set(core)
    for d in prev:
        both = sorted(core_set & draws[d])
        for i, a in enumerate(both):
            for b in both[i + 1 :]:
                pairs[(a, b)] += 1
    return [
        {"pair": list(p), "count": c}
        for p, c in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    ]


def regularity_checkup(
    block: dict,
    draws: dict[str, frozenset[int]],
    target_date: str,
) -> dict:
    """对照用户列出的彩票规律逐条体检置信核 (全部描述性, 不改变 25% 期望).

    - 今天≠昨天: 与昨日开奖重叠数 (drop_yesterday 构造下应为 0);
    - 非全热非全冷: 核内冷/温/热结构计数;
    - 不重复历史: 核与史上任一期开奖的最大重叠 (k 号全含于某期 = 从未发生);
    - 成对: 核内历史共现最多的号码对 (观察用)。"""
    core = block.get("core") or []
    core_set = set(core)
    yesterday = set(block.get("dropped_yesterday") or [])
    temps = Counter(r["temp"] for r in block.get("rows", []))
    hot = sum(c for t, c in temps.items() if t == "热")
    cold = sum(c for t, c in temps.items() if t.startswith("冷"))
    warm = len(core) - hot - cold
    prev = prior_dates(draws, target_date)
    max_overlap = max((len(core_set & draws[d]) for d in prev), default=0)
    return {
        "k": len(core),
        "yesterday_overlap": len(core_set & yesterday),
        "temp_mix": {"hot": hot, "warm": warm, "cold": cold},
        "all_hot": hot == len(core) and len(core) > 0,
        "all_cold": cold == len(core) and len(core) > 0,
        "max_hist_overlap": max_overlap,
        "n_hist_draws": len(prev),
        "top_pairs": top_pairs_in_core(draws, target_date, core),
    }


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
def _rate_str(block: dict) -> str:
    r = block.get("empirical_rate")
    ci = block.get("empirical_ci")
    if r is None or ci is None:
        return "历史实测 —"
    return f"历史实测命中率 {r:.1%} (95% CI [{ci[0]:.1%}, {ci[1]:.1%}], 覆盖 25%)"


def _render_checkup(chk: dict | None) -> list[str]:
    """彩票规律体检段 (描述性; 逐条对照用户关心的规律, 不改变 25% 期望)。"""
    if not chk:
        return []
    mix = chk.get("temp_mix", {})
    mix_ok = not chk.get("all_hot") and not chk.get("all_cold")
    pairs = chk.get("top_pairs") or []
    pair_str = (
        ", ".join(
            f"{p['pair'][0]:02d}+{p['pair'][1]:02d}(共现{p['count']}次)" for p in pairs
        )
        if pairs
        else "—"
    )
    return [
        "",
        "## 🩺 彩票规律体检 (描述性对照, 不改变 25% 期望)",
        "",
        "| 规律 | 本核状态 | 说明 |",
        "|------|---------|------|",
        f"| 今天≠昨天 | 与昨日重叠 **{chk.get('yesterday_overlap', 0)}** 个 | "
        "构造上已剔除昨日号 (drop_yesterday) |",
        f"| 非全热非全冷 | 热 {mix.get('hot', 0)} / 温 {mix.get('warm', 0)} / "
        f"冷 {mix.get('cold', 0)} | {'结构健康 ✅' if mix_ok else '全热或全冷 ⚠️ (参考票数自行微调)'} |",
        f"| 不重复历史整期 | 与历史 {chk.get('n_hist_draws', 0)} 期的最大重叠 "
        f"{chk.get('max_hist_overlap', 0)}/{chk.get('k', DEFAULT_K)} | "
        "核全含于某历史期从未发生 (组合学上几乎不可能) |",
        f"| 容易成对的号 | {pair_str} | 历史共现最多的核内号对 (E68/E69: lift≤1.21 无前向 edge) |",
    ]


def render_md(block: dict, target_date: str) -> str:
    k = block["k"]
    core = block["core"]
    lines = [
        f"# 最高置信号核 (E116) — {target_date}",
        "",
        f"> 当日 **全方法投票最多、且不与昨日重复** 的 **{k} 个号码** (drop_yesterday)。",
        f"> {_rate_str(block)} — **逐号命中率恒为 25%** (i.i.d. Bernoulli(0.25))。",
        ">",
        "> ⚠️ **诚实声明**: E116 用 175 天无泄漏回测了"
        "‘今天≠昨天 / 非全热非全冷 / 号码频率 / 成对 / 不重复历史’等彩票规律作为过滤器, "
        "**没有任何一条的命中率 95% CI 下界 > 25%** (最强的‘去昨日号’也只有 27.1%, 不显著)。"
        "所以‘70+ 命中率的最高置信号’事前不可兑现; 这里只是**选号参考的排序/缩池工具**, "
        "帮你从中挑小票, 不承诺 >25% 命中率。想提高‘观测到高命中率’的机会, 见 "
        "HIGH_DENSITY_POOLS.md (缩小池→方差杠杆)。",
        "",
        f"**置信核 ({k} 号)**: `{'  '.join(f'{n:02d}' for n in core)}`",
        "",
        "| 号码 | 全方法票数 | 相对票数 | 近30期出现 | 冷热 | 距上次出现 |",
        "|------|-----------:|---------:|-----------:|------|-----------:|",
    ]
    for r in block["rows"]:
        gap = r["gap"]
        gap_str = f"{gap}期前" if gap is not None else "从未"
        lines.append(
            f"| **{r['number']:02d}** | {r['votes']} | {r['vote_pct']:.0%} | "
            f"{r['recent_count']} | {r['temp']} | {gap_str} |"
        )
    dropped = block.get("dropped_yesterday") or []
    lines += _render_checkup(block.get("regularity_checkup"))
    lines += [
        "",
        f"- 已剔除昨日开出的 {len(dropped)} 个号 (彩票规律: 今天不太可能与昨天全同): "
        f"`{'  '.join(f'{n:02d}' for n in dropped)}`"
        if dropped
        else "- (无昨日开奖记录, 未剔除)",
        f"- 锁定这 {k} 号**全部命中**的概率 = C(20,{k})/C(80,{k}) = "
        f"{p_all_k_null(k):.2e} (≈ 1/{round(1 / max(p_all_k_null(k), 1e-18)):,}) — "
        "几乎不可能; 这也是‘从 WeightedEnsemble 找出当天 10 个开奖号’不可行的同一原因 "
        "(见 experiments/e116_we_recovery/E116_FINDINGS.md)。",
        "",
        f"*generated by confidence_core.py (E116) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def write_outputs(
    block: dict, target_date: str, forecast_dir: Path = FORECAST_DIR
) -> Path:
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "CONFIDENCE_CORE.md"
    md_path.write_text(render_md(block, target_date), encoding="utf-8")
    json.dump(
        {"date": target_date, **block},
        open(out_dir / "confidence_core.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    return md_path


def generate(
    target_date: str,
    forecast_dir: Path = FORECAST_DIR,
    data_csv: Path = DATA_CSV,
    k: int = DEFAULT_K,
) -> Path | None:
    votes = load_today_votes(target_date, forecast_dir)
    if not votes:
        print(f"[confidence_core] no predictions for {target_date}; skip")
        return None
    draws = load_draws(data_csv)
    yesterday = yesterday_numbers(draws, target_date)
    hotcold = hot_cold_counts(draws, target_date)
    gaps = overdue_gaps(draws, target_date)
    block = build_core(votes, yesterday, hotcold, gaps, k=k)
    block["regularity_checkup"] = regularity_checkup(block, draws, target_date)
    path = write_outputs(block, target_date, forecast_dir)
    print(
        f"[confidence_core] size-{k} core (drop_yesterday); "
        f"per-number prob=25% (i.i.d.) -> {path}"
    )
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="E116 最高置信号核 (描述性诚实看板)")
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    args = ap.parse_args()
    generate(args.date, k=args.k)


if __name__ == "__main__":
    main()
