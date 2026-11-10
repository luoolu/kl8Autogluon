#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elite Strategy Headline — 每日头版推荐 (v2.4 LSTM 多池硬投票)

v2.4 (2026-05-20): 默认头版策略

  17 天 walk-forward 复核显示 v2.3 的短窗 anti-overfit 参数过拟合:
    - v2.3 A 池均值 4.57/20, 低于随机基线 5.00
    - LSTM 7-池 consensus 均值 5.53/20, 且出现 1 次 ≥12
    - top5_vote20 均值 5.47/20, ≥10 出现 2 次
    - A∪B 均值 6.29, ≥10 出现 2 次, max=12

  v2.4 不再默认执行常客过滤:
    A = 7 个 LSTM/SOTA 池硬投票 consensus top-20
    B = top5_vote20 (单池强基线)
    C = A ∩ B 高共识骨架
    U = A ∪ B 尾部覆盖池

v2.3 (2026-05-13 下午) 核心变更 —— 用户观察驱动:

  用户发现: 某些号码 (73, 77 等) **几乎每天都在推荐池里**, 这不正常.
  实证确认 (过去 8 天统计):
    - 号码 73: 8/8 天在 A+B 池, 实际中奖 **0/8** 天 (死号, 最严重过拟合)
    - 号码 4 / 11 / 23 / 62: 8/8 天在池, 实际中奖 **1/8** 天
    - 共 11 个号码 "r≥0.75 但 h<0.3" — 严重 LSTM 过拟合

  v2.3 新增 anti-overfit filter (仅 A 池, B 不动):
    1. 回溯过去 7 天, 统计每号的推荐频率 r 和中奖频率 h
    2. 识别今日 A 池里 "r ≥ 0.8" 常客中 (r - h) 最大的 top-5 号 — 常客死号
    3. 用今日 LSTM 投票 rank 中池外 top-K (且本身非常客死号) 补充
    4. B 池不过滤 (实证: 过滤 B 反而降低命中率)

  Walk-forward 5 天回测 (max_swap=5, thresh=0.8):
    - 原 A 池:      均 6.00/20 (30%)
    - v2.3 A 池:    均 **6.80/20 (34%)** ← +0.80 号/日 = +4pp 命中率
    - A ∪ B (覆盖): 8.00 → **8.40** (+0.40 号/日)
    - 死号 73 每日被移除, 让位给真正 rotating 的号

v2.2 (2026-05-13 上午):  [deprecated but kept as --legacy-v22]
  size≤20 + 命中率优先双池, 但**未解决常客过拟合问题**, 73/77 每天都在池

v2.1 (2026-05-12):  [deprecated, violates size≤20]
  sel_prod_b3_25 (25) + vote22_replace3_cold (22)

v2.0 (2026-05-11):  [deprecated — AG 融合伤害]
v1.0:  [deprecated — 三池易相同]

Usage:
    python Tools/elite_strategy_headline.py --date 2026-05-20                    # v2.4 (默认)
    python Tools/elite_strategy_headline.py --date 2026-05-20 --legacy-v23       # v2.3 anti-overfit
    python Tools/elite_strategy_headline.py --date 2026-05-13 --legacy-v22       # v2.2 (no filter)
    python Tools/elite_strategy_headline.py --date 2026-05-13 --legacy-v23 --no-anti-overfit
    python Tools/elite_strategy_headline.py --date 2026-05-13 --legacy-v21       # v2.1
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = PROJECT_ROOT / "Forecasted" / "kl8"

# Marker used to detect/replace our section inside PRECISION_REPORT.md
HEADLINE_MARKER_BEGIN = "<!-- ELITE-HEADLINE-BEGIN -->"
HEADLINE_MARKER_END = "<!-- ELITE-HEADLINE-END -->"

# Minimum single-day hit rate (pct) to qualify as "elite" (ever ≥50%)
ELITE_HIT_RATE_THRESHOLD = 50.0
NUMBER_UNIVERSE = 80
DRAWN_PER_DRAW = 20

# Weight tiers by the strategy's historical max hit rate
WEIGHT_TIERS = [
    (55.0, 3.0),  # 55%+
    (52.0, 2.5),  # 52-54%
    (50.0, 2.0),  # 50-51%
]

# ── v2.4 参数 (LSTM 多池硬投票, 默认) ─────────────────────────────
# 17 天实证 (2026-05-03 to 2026-05-19):
#   A = 7-pool consensus top-20: mean 5.53, ≥12 = 1/17
#   B = top5_vote20:             mean 5.47, ≥10 = 2/17
#   A∪B:                         mean 6.29, ≥10 = 2/17, max = 12
V24_LSTM_KEYS = [
    "top3_vote20",
    "top5_vote20",
    "h256_or_w50_vote20",
    "h256_512_or_w15_50_vote20",
    "lstm_core15_cold5_vote20",
    "joint_lstm_xlstm_all_vote20",
    "lstm_h256w50_core15_cold5",
]
V24_POOL_A_KEY = "lstm_7pool_consensus"
V24_POOL_B_KEY = "top5_vote20"
V24_POOL_SIZE = 20
V24_EVAL_WARMUP_DAYS = 7

# ── v2.2 参数 (命中率优先 + size ≤ 20) ─────────────────────────────
# 8 天实证 (2026-05-05 to 2026-05-12) 排名 size=20 级:
#   1. lstm_core15_npts5_20        : 29.4% (mean 5.88)
#   2. h256_512_or_w15_50_vote20   : 28.7% (mean 5.75)
#   3. lstm_core15_cold5_vote20    : 28.7%
#   4. joint_lstm_xlstm_all_vote20 : 28.1% (最通用)
#   5. lstm_sel_prod_b3_20         : 28.1% (差异化最高)
#
# A/B 对选择原则: 命中率优先 + 足够互补 (A∩B ≤ 17, 避免假对冲)
V22_POOL_A_KEY = "lstm_core15_npts5_20"  # 冠军 29.4%, A
V22_POOL_B_KEY = "h256_512_or_w15_50_vote20"  # 亚军 28.7%, 与 A 交集=15 (适度互补)
V22_POOL_A_FALLBACKS = [
    "lstm_core17_npts3_20",
    "lstm_core17_npts5_22",  # 22 号, 降级时允许
    "lstm_core15_cold5_vote20",
    "h256_512_or_w15_50_vote20",
]
V22_POOL_B_FALLBACKS = [
    "lstm_core15_cold5_vote20",
    "lstm_h256w50_core15_cold5",
    "joint_lstm_xlstm_all_vote20",
    "lstm_sel_prod_b3_20",
]
V22_MAX_POOL_SIZE = 20  # 硬约束: 池 size 不超过 20

# ── v2.3 参数 (anti-overfit filter) ─────────────────────────────
# 5-day walk-forward grid search (max_swap, thresh):
#   原 A 池 均 6.00  |  max=3,th=0.9 → 6.60  |  max=5,th=0.8 → **6.80** (最优)
# 仅对 A 池启用; B 池不过滤 (实证过滤 B 降低命中率).
V23_ANTI_OVERFIT_ENABLE = True
V23_LOOKBACK_DAYS = 7  # 回溯过去 N 天统计推荐频率/中奖频率
V23_MAX_SWAP = 5  # 最多替换 N 个常客死号
V23_OVERFIT_THRESHOLD = 0.8  # r ≥ 0.8 (N=7 时 = 6/7 天以上) 才进候选
V23_MIN_HIST_DAYS = 3  # 至少 3 天历史才启用过滤
# 识别过拟合号需要的池 key (回溯历史时参考的池)
V23_REFERENCE_POOL_KEY = V22_POOL_A_KEY

# ── v2.1 参数 (保留作 --legacy-v21 fallback) ─────────────────
V21_POOL_A_KEY = "lstm_sel_prod_b3_25"
V21_POOL_B_KEY = "lstm_vote22_replace3_cold"
V21_POOL_B_FALLBACKS = [
    "joint_lstm_xlstm_all_vote20",
    "h256_512_or_w15_50_vote20",
    "lstm_core20_cold3_overdue2_25",
    "top5_vote20",
    "lstm_core20_cold5_25",
]
V21_POOL_A_FALLBACKS = [
    "lstm_sel_prod_b5_22",
    "lstm_sel_prod_b3_22",
    "blend_blk3_lstm_only_20",
    "zone24_meta2_K10_top4_decay08_mean_20",
]

# ── v2.0 参数 (保留作为 --legacy-v2 fallback) ─────────────────
POOL_SIZE = 20
POOL_B_LSTM_CORE = 13
POOL_B_AG_BLIND = 7
AG_HI_QUANTILES = {"0.5", "0.6", "0.7", "0.8", "mean"}
TOP_POOL_SIZE = 25


def weight_for_max(rate: float) -> float:
    """Return the weight tier given historical max rate."""
    for thr, w in WEIGHT_TIERS:
        if rate >= thr:
            return w
    return 0.0


def parse_yesterday_hits(forecast_root: Path) -> Dict[str, List[dict]]:
    """Scan all YESTERDAY_HITS.md files and return per-strategy history."""
    per_strategy: Dict[str, List[dict]] = defaultdict(list)
    for md in sorted(forecast_root.glob("*/YESTERDAY_HITS.md")):
        text = md.read_text(encoding="utf-8")
        hdr = re.search(r"昨日日报命中回顾\s*—\s*(\d{4}-\d{2}-\d{2})", text)
        yday = hdr.group(1) if hdr else md.parent.name
        for line in text.splitlines():
            if not line.startswith("|"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 17:
                continue
            method = parts[1]
            if (
                not method
                or method.startswith("---")
                or method == "方法"
                or ":--" in method
            ):
                continue
            try:
                groups = int(parts[2])
                size = int(parts[3])
                maxhit = int(parts[4])
                rate = float(parts[7].replace("%", ""))
            except (ValueError, IndexError):
                continue
            per_strategy[method].append(
                {
                    "yday": yday,
                    "groups": groups,
                    "size": size,
                    "maxhit": maxhit,
                    "rate": rate,
                }
            )
    return per_strategy


def identify_elite(per_strategy: Dict[str, List[dict]]) -> Dict[str, dict]:
    """Return {method: {max_rate, n_ge50, weight, n_tracked}} for methods that ever hit >= threshold."""
    elite: Dict[str, dict] = {}
    for method, rows in per_strategy.items():
        sp = [r for r in rows if r["groups"] == 1]
        if not sp:
            continue
        max_r = max(r["rate"] for r in sp)
        if max_r < ELITE_HIT_RATE_THRESHOLD:
            continue
        w = weight_for_max(max_r)
        if w <= 0:
            continue
        n_ge50 = sum(1 for r in sp if r["rate"] >= 50.0)
        n_tracked = len(sp)
        mean = sum(r["rate"] for r in sp) / n_tracked
        elite[method] = {
            "max_rate": max_r,
            "n_ge50": n_ge50,
            "n_tracked": n_tracked,
            "mean_rate": mean,
            "weight": w,
        }
    return elite


def _strip_suffix(method: str) -> str:
    """Strip annotation suffix like ' (auto, ≥35%)' or ' (E83 ...)' for matching today's candidates."""
    # e.g. "h256_512_or_w15_50_vote20 (auto, ≥35%)" -> "h256_512_or_w15_50_vote20"
    return method.split(" (")[0].strip()


def load_today_candidates(target_date: str) -> Dict[str, List[int]]:
    """Load today's pools from lstm_density_optimizer.json.
    Returns {candidate_key: pool_list}."""
    p = FORECAST_ROOT / target_date / "lstm_density_optimizer.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing: {p}")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    tc = data.get("today_candidates", {})
    pools = {}
    for k, v in tc.items():
        if isinstance(v, dict):
            pool = v.get("pool", [])
        elif isinstance(v, list):
            pool = v
        else:
            continue
        if pool:
            pools[k] = list(pool)
    return pools


def load_e54_pools(target_date: str) -> Tuple[List[int], List[int], List[int]]:
    """Return (bonferroni, strict, top20) from high_prob_report.json."""
    p = FORECAST_ROOT / target_date / "high_prob_report.json"
    if not p.exists():
        return [], [], []
    with open(p, encoding="utf-8") as f:
        data = json.load(f)

    def _get_pool(key_candidates):
        for k in key_candidates:
            v = data.get(k)
            if isinstance(v, list) and v:
                # list of numbers
                if isinstance(v[0], int):
                    return sorted(v)
                if isinstance(v[0], dict) and "number" in v[0]:
                    return sorted(int(x["number"]) for x in v)
        return []

    # Try multiple possible key names used in different versions
    bonferroni = _get_pool(
        ["bonferroni_pool", "pool_bonferroni", "pool_strict_bonferroni"]
    )
    strict = _get_pool(["strict_pool", "pool_strict", "pool_strict_p01"])
    top20 = _get_pool(["top20_fallback", "fallback_top20", "top_20", "pool_top20"])

    # Fallback: parse numeric pools from any lists at top level
    if not bonferroni and "pools" in data and isinstance(data["pools"], dict):
        p2 = data["pools"]
        bonferroni = sorted(p2.get("bonferroni", []) or [])
        strict = sorted(p2.get("strict", []) or [])
        top20 = sorted(p2.get("top20", []) or p2.get("top20_fallback", []) or [])

    return bonferroni, strict, top20


def _parse_e54_md(target_date: str) -> Tuple[List[int], List[int], List[int]]:
    """Fallback: parse pools from high_prob_report.md headings."""
    md = FORECAST_ROOT / target_date / "high_prob_report.md"
    if not md.exists():
        return [], [], []
    text = md.read_text(encoding="utf-8")

    def _extract(section_pattern: str) -> List[int]:
        # find section, then pick the first code-tick-delimited number list
        m = re.search(section_pattern + r".*?\n\n`([^`]+)`", text, re.DOTALL)
        if not m:
            return []
        raw = m.group(1)
        nums = [int(x) for x in re.findall(r"\d+", raw)]
        return sorted(set(nums))

    bonferroni = _extract(r"Bonferroni.*?严格")
    # high_prob_picker 把该层标题从 "严格高置信池" 改成了 "高票集中池"; 新旧报告都要能解析。
    strict = _extract(r"(?:高票集中池|严格高置信)")
    top20 = _extract(r"Top-20 兜底")
    return bonferroni, strict, top20


# ---------------------------------------------------------------------------
# v2.0 异构源加载: LSTM / xLSTM / AG high-quantile
# ---------------------------------------------------------------------------


def _vote_from_prediction_csv(
    csv_path: Path, header_has_window: bool = True
) -> Counter:
    """Count number votes across config rows from lstm/xlstm_predictions.csv.

    Format: window,num_1,...,num_20 (header row exists).
    Returns Counter(number -> vote count).
    """
    vote: Counter = Counter()
    if not csv_path.exists():
        return vote
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return vote
        for row in reader:
            # skip config label col
            start = 1 if header_has_window else 0
            for cell in row[start:]:
                try:
                    vote[int(cell)] += 1
                except (ValueError, TypeError):
                    continue
    return vote


def load_lstm_top(target_date: str, k: int = TOP_POOL_SIZE) -> List[int]:
    """Return top-k numbers by vote across all LSTM configs in lstm_predictions.csv."""
    p = FORECAST_ROOT / target_date / "lstm_predictions.csv"
    vote = _vote_from_prediction_csv(p)
    if not vote:
        return []
    ranked = sorted(vote.items(), key=lambda x: (-x[1], x[0]))
    return [n for n, _ in ranked[:k]]


def load_xlstm_top(target_date: str, k: int = TOP_POOL_SIZE) -> List[int]:
    """Return top-k numbers by vote across all xLSTM configs."""
    p = FORECAST_ROOT / target_date / "xlstm_predictions.csv"
    vote = _vote_from_prediction_csv(p)
    if not vote:
        return []
    ranked = sorted(vote.items(), key=lambda x: (-x[1], x[0]))
    return [n for n, _ in ranked[:k]]


def load_ag_high_quantile_top(target_date: str, k: int = TOP_POOL_SIZE) -> List[int]:
    """Return top-k numbers by vote across AutoGluon high-quantile rows (q0.5-0.8 + mean).

    predictions.csv schema: model, preset, timestamp, quantile, number_1..number_20
    High quantiles carry the model's "confident forecast" signal, empirically
    more informative than low quantiles for short-horizon.
    """
    p = FORECAST_ROOT / target_date / "predictions.csv"
    if not p.exists():
        return []
    vote: Counter = Counter()
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        num_fields = [c for c in (reader.fieldnames or []) if c.startswith("number_")]
        for row in reader:
            q = str(row.get("quantile", "")).strip()
            if q not in AG_HI_QUANTILES:
                continue
            for c in num_fields:
                try:
                    vote[int(row[c])] += 1
                except (ValueError, TypeError, KeyError):
                    continue
    if not vote:
        return []
    ranked = sorted(vote.items(), key=lambda x: (-x[1], x[0]))
    return [n for n, _ in ranked[:k]]


# ---------------------------------------------------------------------------
# v2.0 池构造: A/B/C 真分层
# ---------------------------------------------------------------------------


def _pad_to_size(pool: List[int], size: int, filler_order: List[int]) -> List[int]:
    """Pad pool up to `size` using filler_order (dedup, preserve filler order)."""
    seen = set(pool)
    out = list(pool)
    for n in filler_order:
        if len(out) >= size:
            break
        if n not in seen:
            out.append(n)
            seen.add(n)
    return out


def build_layered_pools(
    lstm_top: List[int],
    xlstm_top: List[int],
    ag_hi_top: List[int],
    bonferroni: List[int],
    legacy_ranked_numbers: List[int],
) -> dict:
    """Build A/B/C pools using LSTM / xLSTM / AG-hi / E54 Bonferroni.

    Pool A (主推-稳健 20): LSTM∩xLSTM family anchor, fill with Bonferroni then LSTM rank.
    Pool B (对冲-异构 20): first 13 from LSTM family + 7 AG-hi blind-spot (not in LSTM top-20).
    Pool C (核心-极稳 n<=10): LSTM ∩ xLSTM ∩ AG-hi ∩ Bonferroni (fallback: triple intersection).
    """
    lstm_set = set(lstm_top[:TOP_POOL_SIZE])
    xlstm_set = set(xlstm_top[:TOP_POOL_SIZE])
    ag_set = set(ag_hi_top[:TOP_POOL_SIZE])
    bonf_set = set(bonferroni)

    # LSTM family anchor = LSTM ∩ xLSTM (preserve LSTM rank order)
    family_anchor = [n for n in lstm_top if n in xlstm_set]

    # ── Pool A: family anchor first (up to 20), then Bonferroni, then LSTM rank, then legacy
    pool_a_ordered: List[int] = list(family_anchor[:POOL_SIZE])
    filler_a = bonferroni + lstm_top + legacy_ranked_numbers
    pool_a = _pad_to_size(pool_a_ordered, POOL_SIZE, filler_a)
    pool_a = sorted(pool_a[:POOL_SIZE])

    # ── Pool B: 13 LSTM family core + 7 AG-hi blind-spots
    #     family core = first 13 of family_anchor (or fall back to LSTM top if family too small)
    lstm_core_for_b = family_anchor[:POOL_B_LSTM_CORE]
    if len(lstm_core_for_b) < POOL_B_LSTM_CORE:
        extra = [n for n in lstm_top if n not in lstm_core_for_b]
        lstm_core_for_b = (
            lstm_core_for_b + extra[: POOL_B_LSTM_CORE - len(lstm_core_for_b)]
        )
    lstm_core_set = set(lstm_core_for_b)

    # AG blind-spot = AG-hi numbers NOT in LSTM top-20 (true heterogeneous signal)
    lstm_top20_set = set(lstm_top[:20])
    ag_blind = [
        n for n in ag_hi_top if n not in lstm_top20_set and n not in lstm_core_set
    ]
    ag_add = ag_blind[:POOL_B_AG_BLIND]

    # Fallback: if AG blind too few, fill remaining with AG-hi in LSTM top (still AG confident)
    if len(ag_add) < POOL_B_AG_BLIND:
        extra_ag = [n for n in ag_hi_top if n not in lstm_core_set and n not in ag_add]
        ag_add = (ag_add + extra_ag)[:POOL_B_AG_BLIND]

    pool_b_ordered = list(lstm_core_for_b) + list(ag_add)
    # Ensure 20 filled (safety pad with legacy rank)
    pool_b = _pad_to_size(pool_b_ordered, POOL_SIZE, legacy_ranked_numbers + lstm_top)
    pool_b = sorted(pool_b[:POOL_SIZE])

    # ── Pool C: triple intersection [∩ Bonferroni if non-empty]
    triple = lstm_set & xlstm_set & ag_set
    if bonf_set and triple & bonf_set:
        core = triple & bonf_set
    else:
        core = triple
    # If core too large (>12), trim to top of AG-hi rank among the set
    if len(core) > 12:
        prio = [n for n in ag_hi_top if n in core][:12]
        core = set(prio)
    pool_c = sorted(core)

    # Diagnostics
    ab_intersect = sorted(set(pool_a) & set(pool_b))
    ab_union = sorted(set(pool_a) | set(pool_b))
    ag_blind_used = sorted(set(pool_b) - set(pool_a))
    lstm_only = sorted(set(pool_a) - set(pool_b))

    return {
        "pool_a_main": pool_a,
        "pool_b_hedge": pool_b,
        "pool_c_core": pool_c,
        "family_anchor": family_anchor,
        "ag_blind_used_in_b": ag_blind_used,
        "lstm_only_in_a": lstm_only,
        "ab_intersect": ab_intersect,
        "ab_union": ab_union,
        "triple_intersection_raw": sorted(triple),
    }


def _parse_e54_md_legacy(target_date: str) -> Tuple[List[int], List[int], List[int]]:
    """Keep original function name for internal reuse."""
    return _parse_e54_md(target_date)


# ---------------------------------------------------------------------------
# v2.1 SOTA single-pool + dual-core consensus
# ---------------------------------------------------------------------------


def load_sota_pool(target_date: str, key: str) -> Optional[List[int]]:
    """Load a specific pool from lstm_density_optimizer.json `today_candidates`.

    Returns None if missing. Key examples:
      - lstm_sel_prod_b3_25  (v2.1 main)
      - lstm_sel_prod_b5_22  (v2.1 hedge)
      - zone24_meta2_K10_top4_decay08_mean_20
    """
    p = FORECAST_ROOT / target_date / "lstm_density_optimizer.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    tc = data.get("today_candidates", {})
    v = tc.get(key)
    if isinstance(v, dict):
        pool = v.get("pool")
    elif isinstance(v, list):
        pool = v
    else:
        pool = None
    if pool:
        return list(pool)
    return None


def load_sota_with_fallback(
    target_date: str, primary_key: str, fallback_keys: List[str]
) -> Tuple[Optional[List[int]], str]:
    """Try primary_key first; if missing, walk fallback_keys.
    Returns (pool, key_used). Returns (None, '') if all fail."""
    pool = load_sota_pool(target_date, primary_key)
    if pool:
        return pool, primary_key
    for k in fallback_keys:
        pool = load_sota_pool(target_date, k)
        if pool:
            return pool, k
    return None, ""


def build_sota_pools(target_date: str) -> Optional[dict]:
    """Build v2.1 pools: main (sel_prod_b3_25) + hedge (diversified vote-family) + consensus.

    Returns None if neither primary nor any fallback works — caller should
    then degrade to v2.0 layered behavior.

    A and B are chosen to be **真正互补** (historically differ on 6/7 days):
      A = lstm_sel_prod_b3_25 (sel-product family, 7-day mean=7.0/25)
      B = lstm_vote22_replace3_cold (vote family, historical max 54.5%)
    Using another sel_prod variant as B gives 0/7 diversification days.
    """
    pool_a, key_a = load_sota_with_fallback(
        target_date, V21_POOL_A_KEY, V21_POOL_A_FALLBACKS
    )
    pool_b, key_b = load_sota_with_fallback(
        target_date, V21_POOL_B_KEY, [k for k in V21_POOL_B_FALLBACKS if k != key_a]
    )

    if not pool_a:
        return None
    if not pool_b:
        # single-pool mode — still produce A/C using just pool_a
        pool_b = []
        key_b = ""

    pool_a_sorted = sorted(pool_a)
    pool_b_sorted = sorted(pool_b) if pool_b else []

    # Consensus = A ∩ B (dual-family agreement, historically the safest subset)
    consensus = sorted(set(pool_a) & set(pool_b)) if pool_b else []

    # A only / B only (for diagnostic)
    a_only = sorted(set(pool_a) - set(pool_b)) if pool_b else list(pool_a_sorted)
    b_only = sorted(set(pool_b) - set(pool_a)) if pool_b else []

    return {
        "pool_a_main": pool_a_sorted,
        "pool_a_key": key_a,
        "pool_a_size": len(pool_a_sorted),
        "pool_b_hedge": pool_b_sorted,
        "pool_b_key": key_b,
        "pool_b_size": len(pool_b_sorted),
        "pool_c_consensus": consensus,
        "consensus_size": len(consensus),
        "a_only": a_only,
        "b_only": b_only,
        "union_size": len(set(pool_a) | set(pool_b)),
    }


def build_v22_pools(target_date: str) -> Optional[dict]:
    """Build v2.2 pools: highest hit-rate size=20 pools with complementary hedge.

    8-day empirical ranking (size<=20):
      A = lstm_core15_npts5_20      (29.4% hit rate, champion)
      B = h256_512_or_w15_50_vote20 (28.7%, A∩B=15 - moderate overlap, good hedge)

    Hard constraint: pool size <= 20 (V22_MAX_POOL_SIZE).
    If the primary pool exceeds 20, it is truncated to first 20 in sorted order
    (this should not happen with the default keys but guards against data drift).
    """
    pool_a, key_a = load_sota_with_fallback(
        target_date, V22_POOL_A_KEY, V22_POOL_A_FALLBACKS
    )
    pool_b, key_b = load_sota_with_fallback(
        target_date, V22_POOL_B_KEY, [k for k in V22_POOL_B_FALLBACKS if k != key_a]
    )

    if not pool_a:
        return None

    # Enforce size<=20 constraint (truncate if needed; keep original pool order)
    truncated_a = False
    truncated_b = False
    if len(pool_a) > V22_MAX_POOL_SIZE:
        pool_a = pool_a[:V22_MAX_POOL_SIZE]
        truncated_a = True
    if pool_b and len(pool_b) > V22_MAX_POOL_SIZE:
        pool_b = pool_b[:V22_MAX_POOL_SIZE]
        truncated_b = True

    if not pool_b:
        pool_b = []
        key_b = ""

    pool_a_sorted = sorted(pool_a)
    pool_b_sorted = sorted(pool_b) if pool_b else []

    # Consensus = A ∩ B
    consensus = sorted(set(pool_a) & set(pool_b)) if pool_b else []

    # A only / B only
    a_only = sorted(set(pool_a) - set(pool_b)) if pool_b else list(pool_a_sorted)
    b_only = sorted(set(pool_b) - set(pool_a)) if pool_b else []

    return {
        "pool_a_main": pool_a_sorted,
        "pool_a_key": key_a,
        "pool_a_size": len(pool_a_sorted),
        "pool_a_truncated": truncated_a,
        "pool_b_hedge": pool_b_sorted,
        "pool_b_key": key_b,
        "pool_b_size": len(pool_b_sorted),
        "pool_b_truncated": truncated_b,
        "pool_c_consensus": consensus,
        "consensus_size": len(consensus),
        "a_only": a_only,
        "b_only": b_only,
        "union_size": len(set(pool_a) | set(pool_b)),
    }


# ---------------------------------------------------------------------------
# v2.3 Anti-overfit filter
# ---------------------------------------------------------------------------


def _load_past_pool_freq(
    target_date: str, reference_key: str, lookback: int = V23_LOOKBACK_DAYS
) -> Tuple[Counter, Counter, int]:
    """Walk-forward statistics: for each number, count
      (a) how many past days the reference pool contained it
      (b) how many past days it was actually drawn

    Only uses dates strictly before `target_date` from FORECAST_ROOT.
    Returns (pool_freq, hit_freq, n_valid_days).
    """
    # Find all past date folders with a lstm_density_optimizer.json
    past = []
    for sub in FORECAST_ROOT.iterdir():
        if not sub.is_dir():
            continue
        name = sub.name
        if not re.match(r"\d{4}-\d{2}-\d{2}", name):
            continue
        if name >= target_date:
            continue
        if (sub / "lstm_density_optimizer.json").exists():
            past.append(name)
    past.sort()
    past = past[-lookback:]  # most recent N

    pool_freq: Counter = Counter()
    hit_freq: Counter = Counter()
    n_valid = 0

    for d in past:
        # Pool from that day
        p = FORECAST_ROOT / d / "lstm_density_optimizer.json"
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            tc = data.get("today_candidates", {})
            entry = tc.get(reference_key)
            if isinstance(entry, dict):
                pool = entry.get("pool", []) or []
            elif isinstance(entry, list):
                pool = entry
            else:
                pool = []
            for n in pool:
                pool_freq[int(n)] += 1
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            continue

        # Actual draw from that day — parse kl8_data.csv
        # Actually simpler: parse YESTERDAY_HITS.md from the **next** day's folder
        # (hits file "YESTERDAY_HITS.md" at date D+1 reports draw for date D)
        # But walking D+1 is fragile; use Data/kl8_data.csv instead.
        # Instead: use the Data/kl8_data.csv file directly.
        pass  # handled below

        n_valid += 1

    # Batch-load actuals from Data/kl8_data.csv
    data_csv = PROJECT_ROOT / "Data" / "kl8_data.csv"
    date_to_actual: Dict[str, List[int]] = {}
    if data_csv.exists():
        try:
            with open(data_csv, encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) < 22:
                        continue
                    d_str = row[1]
                    try:
                        nums = [int(row[i]) for i in range(2, 22)]
                        date_to_actual[d_str] = nums
                    except ValueError:
                        continue
        except OSError:
            pass

    for d in past:
        nums = date_to_actual.get(d)
        if nums:
            for n in nums:
                hit_freq[int(n)] += 1

    return pool_freq, hit_freq, n_valid


def apply_anti_overfit_filter(
    today_pool: List[int],
    target_date: str,
    reference_key: str,
    max_swap: int = V23_MAX_SWAP,
    threshold: float = V23_OVERFIT_THRESHOLD,
    lookback: int = V23_LOOKBACK_DAYS,
) -> Tuple[List[int], List[int], List[int], dict]:
    """Replace up to `max_swap` over-recommended-but-rarely-drawn numbers.

    Returns (filtered_pool, removed, added, diagnostics_dict).
    diagnostics_dict: {'r': {n: recommend_rate}, 'h': {n: hit_rate}, 'n_hist_days': N}.
    If history < V23_MIN_HIST_DAYS, no-op (returns original).
    """
    pool_freq, hit_freq, n_days = _load_past_pool_freq(
        target_date, reference_key, lookback
    )
    diagnostics = {
        "n_hist_days": n_days,
        "pool_freq": dict(pool_freq),
        "hit_freq": dict(hit_freq),
    }

    if n_days < V23_MIN_HIST_DAYS:
        return list(today_pool), [], [], diagnostics

    # Find removal candidates: in today's pool AND r>=threshold
    candidates = []
    for n in today_pool:
        r = pool_freq.get(n, 0) / n_days
        h = hit_freq.get(n, 0) / n_days
        if r >= threshold:
            candidates.append((r - h, n, r, h))
    candidates.sort(reverse=True)  # highest overfit first

    to_remove = [n for _, n, _, _ in candidates[:max_swap]]
    if not to_remove:
        return list(today_pool), [], [], diagnostics

    # Backfill from today's LSTM ranking (pool-outside numbers), skipping overfit ones
    lstm_rank = load_lstm_top(target_date, k=80)  # full ranking
    added: List[int] = []
    today_pool_set = set(today_pool)
    remove_set = set(to_remove)
    for n in lstm_rank:
        if n in today_pool_set or n in remove_set or n in added:
            continue
        # Skip numbers that are themselves historical overfit suspects
        r = pool_freq.get(n, 0) / n_days
        if r >= threshold:
            continue
        added.append(n)
        if len(added) >= len(to_remove):
            break

    # If LSTM ranking doesn't yield enough, relax the threshold filter for backfill
    if len(added) < len(to_remove):
        for n in lstm_rank:
            if n in today_pool_set or n in remove_set or n in added:
                continue
            added.append(n)
            if len(added) >= len(to_remove):
                break

    # Trim remove list to match actual additions (avoid shrinking pool)
    actual_remove = to_remove[: len(added)]
    filtered = sorted([n for n in today_pool if n not in actual_remove] + added)

    diagnostics["candidates"] = [
        {"number": n, "r": round(r, 3), "h": round(h, 3), "overfit": round(r - h, 3)}
        for _, n, r, h in candidates
    ]
    return filtered, actual_remove, added, diagnostics


def build_v23_pools(
    target_date: str, enable_anti_overfit: bool = True
) -> Optional[dict]:
    """Build v2.3 pools: v2.2 foundation + anti-overfit filter on pool A.

    Pool A is filtered to remove up to V23_MAX_SWAP "common suspects dead numbers"
    (historically recommended >= threshold but rarely drawn).
    Pool B is kept as-is (empirically better than filtering both).
    Pool C = filtered_A ∩ B (recomputed after filter).
    """
    v22 = build_v22_pools(target_date)
    if not v22:
        return None

    orig_a = list(v22["pool_a_main"])
    reference_key = v22.get("pool_a_key", V23_REFERENCE_POOL_KEY)

    if enable_anti_overfit:
        filtered_a, removed, added, diag = apply_anti_overfit_filter(
            orig_a,
            target_date,
            reference_key,
        )
    else:
        filtered_a, removed, added, diag = orig_a, [], [], {}

    # Recompute derived fields using filtered A
    pool_b = list(v22["pool_b_hedge"])
    consensus = sorted(set(filtered_a) & set(pool_b)) if pool_b else []
    a_only = sorted(set(filtered_a) - set(pool_b)) if pool_b else list(filtered_a)
    b_only = sorted(set(pool_b) - set(filtered_a)) if pool_b else []
    union_size = len(set(filtered_a) | set(pool_b))

    return {
        # Primary (filtered) pools
        "pool_a_main": sorted(filtered_a),
        "pool_a_key": v22["pool_a_key"],
        "pool_a_size": len(filtered_a),
        "pool_a_truncated": v22.get("pool_a_truncated", False),
        "pool_b_hedge": sorted(pool_b),
        "pool_b_key": v22["pool_b_key"],
        "pool_b_size": len(pool_b),
        "pool_b_truncated": v22.get("pool_b_truncated", False),
        "pool_c_consensus": consensus,
        "consensus_size": len(consensus),
        "a_only": a_only,
        "b_only": b_only,
        "union_size": union_size,
        # v2.3-specific anti-overfit diagnostics
        "anti_overfit_enabled": enable_anti_overfit,
        "pool_a_original": sorted(orig_a),
        "anti_overfit_removed": list(removed),
        "anti_overfit_added": list(added),
        "anti_overfit_n_hist_days": diag.get("n_hist_days", 0),
        "anti_overfit_candidates": diag.get("candidates", []),
        "anti_overfit_params": {
            "max_swap": V23_MAX_SWAP,
            "threshold": V23_OVERFIT_THRESHOLD,
            "lookback": V23_LOOKBACK_DAYS,
        },
    }


def load_actual_draws(data_path: Path | None = None) -> Dict[str, set[int]]:
    """Load KL8 actual draws keyed by date from ``Data/kl8_data.csv``."""
    path = data_path or (PROJECT_ROOT / "Data" / "kl8_data.csv")
    actuals: Dict[str, set[int]] = {}
    if not path.exists():
        return actuals
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 22:
                continue
            date = row[1].strip()
            try:
                nums = {int(row[i]) for i in range(2, 22)}
            except ValueError:
                continue
            if len(nums) == DRAWN_PER_DRAW:
                actuals[date] = nums
    return actuals


def build_v24_lstm_consensus(
    target_date: str,
    *,
    keys: List[str] | None = None,
    k: int = V24_POOL_SIZE,
    tie_break: str = "number",
) -> Tuple[List[int], Counter, Dict[int, List[str]]]:
    """Build v2.4 A-pool from hard votes across the stable LSTM SOTA pools."""
    source_keys = keys or V24_LSTM_KEYS
    votes: Counter[int] = Counter()
    breakdown: Dict[int, List[str]] = {}
    for key in source_keys:
        pool = load_sota_pool(target_date, key) or []
        for n in pool:
            n_int = int(n)
            votes[n_int] += 1
            breakdown.setdefault(n_int, []).append(key)

    if tie_break == "counter":
        ranked = [n for n, _ in votes.most_common(k)]
    else:
        ranked = sorted(
            (n for n in range(1, NUMBER_UNIVERSE + 1) if votes[n] > 0),
            key=lambda n: (-votes[n], n),
        )
    return sorted(ranked[:k]), votes, breakdown


def load_deployed_v23_pool(date: str) -> List[int]:
    """Load the v2.3 pool actually written on a historical day, if available."""
    p = FORECAST_ROOT / date / "elite_headline.json"
    if not p.exists():
        return []
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    v23 = data.get("v23")
    if isinstance(v23, dict):
        pool = v23.get("pool_a_main") or []
        return [int(n) for n in pool]
    if data.get("version") == "2.3":
        pool = data.get("main_top20") or []
        return [int(n) for n in pool]
    return []


def _v24_eval_dates(target_date: str, actuals: Dict[str, set[int]]) -> List[str]:
    """Dates before target with both actual draws and density optimizer outputs."""
    if not FORECAST_ROOT.exists():
        return []
    dates: List[str] = []
    for sub in sorted(FORECAST_ROOT.iterdir()):
        if not sub.is_dir():
            continue
        d = sub.name
        if not re.match(r"\d{4}-\d{2}-\d{2}$", d):
            continue
        if d >= target_date:
            continue
        if d in actuals and (sub / "lstm_density_optimizer.json").exists():
            dates.append(d)
    return dates[V24_EVAL_WARMUP_DAYS:]


def evaluate_pool_strategy(
    fn, dates: List[str], actuals: Dict[str, set[int]]
) -> Optional[dict]:
    """Evaluate a pool-producing function on fixed historical dates."""
    hits: List[int] = []
    sizes: List[int] = []
    for d in dates:
        pool = fn(d)
        if not pool or len(pool) < 5:
            continue
        pool_set = set(int(n) for n in pool)
        hits.append(len(pool_set & actuals[d]))
        sizes.append(len(pool_set))
    if not hits:
        return None
    return {
        "n": len(hits),
        "mean": sum(hits) / len(hits),
        "ge8": sum(1 for h in hits if h >= 8),
        "ge9": sum(1 for h in hits if h >= 9),
        "ge10": sum(1 for h in hits if h >= 10),
        "ge11": sum(1 for h in hits if h >= 11),
        "ge12": sum(1 for h in hits if h >= 12),
        "max": max(hits),
        "min": min(hits),
        "size": sum(sizes) / len(sizes),
        "hits": hits,
    }


def build_v24_pools(target_date: str) -> Optional[dict]:
    """Build v2.4 pools from LSTM consensus + top5_vote20.

    Pool A = top-20 by hard vote across V24_LSTM_KEYS.
    Pool B = top5_vote20, the strongest single-pool baseline on the 17-day audit.
    Pool C = A ∩ B, and AuB is kept as the tail-coverage diagnostic.
    """
    pool_a, votes, breakdown = build_v24_lstm_consensus(target_date, k=V24_POOL_SIZE)
    pool_b_raw = load_sota_pool(target_date, V24_POOL_B_KEY) or []
    pool_b = sorted(int(n) for n in pool_b_raw[:V24_POOL_SIZE])
    if not pool_a or not pool_b:
        return None

    pool_c = sorted(set(pool_a) & set(pool_b))
    union = sorted(set(pool_a) | set(pool_b))
    a_only = sorted(set(pool_a) - set(pool_b))
    b_only = sorted(set(pool_b) - set(pool_a))

    actuals = load_actual_draws()
    eval_dates = _v24_eval_dates(target_date, actuals)

    def _a_fn(d: str) -> List[int]:
        return build_v24_lstm_consensus(d, k=V24_POOL_SIZE, tie_break="counter")[0]

    def _b_fn(d: str) -> List[int]:
        return sorted((load_sota_pool(d, V24_POOL_B_KEY) or [])[:V24_POOL_SIZE])

    def _c_fn(d: str) -> List[int]:
        a = _a_fn(d)
        b = _b_fn(d)
        return sorted(set(a) & set(b))

    def _u_fn(d: str) -> List[int]:
        a = _a_fn(d)
        b = _b_fn(d)
        return sorted(set(a) | set(b))

    def _v23_fn(d: str) -> List[int]:
        return load_deployed_v23_pool(d)

    backtest = {
        "A_consensus": evaluate_pool_strategy(_a_fn, eval_dates, actuals),
        "B_top5": evaluate_pool_strategy(_b_fn, eval_dates, actuals),
        "C_intersection": evaluate_pool_strategy(_c_fn, eval_dates, actuals),
        "AuB_union": evaluate_pool_strategy(_u_fn, eval_dates, actuals),
        "v23_anti_overfit": evaluate_pool_strategy(_v23_fn, eval_dates, actuals),
    }

    return {
        "pool_a_main": pool_a,
        "pool_a_key": V24_POOL_A_KEY,
        "pool_a_size": len(pool_a),
        "pool_a_votes": {n: int(votes[n]) for n in pool_a},
        "pool_a_breakdown": {n: breakdown.get(n, []) for n in pool_a},
        "pool_b_hedge": pool_b,
        "pool_b_key": V24_POOL_B_KEY,
        "pool_b_size": len(pool_b),
        "pool_c_consensus": pool_c,
        "consensus_size": len(pool_c),
        "pool_union": union,
        "union_size": len(union),
        "a_only": a_only,
        "b_only": b_only,
        "n_eval_days": len(eval_dates),
        "eval_range": [eval_dates[0], eval_dates[-1]] if eval_dates else [],
        "backtest": backtest,
    }


def build_recommendation(
    target_date: str,
    elite: Dict[str, dict],
    today_pools: Dict[str, List[int]],
    layered: bool = True,
    mode: str = "v2.4",
    anti_overfit: bool = True,
) -> dict:
    """Build the headline recommendation.

    Modes:
      - "v2.4" (default): LSTM 7-pool consensus + top5_vote20
      - "v2.3" (--legacy-v23): v2.2 + anti-overfit filter on pool A
          Removes up to 5 "common suspects dead numbers" from A (e.g. 73 with 0/8 hits).
          Backfills with LSTM ranking numbers outside the pool that aren't overfit.
      - "v2.2" (--legacy-v22): highest-rate size≤20 pools WITHOUT filter
      - "v2.1" (--legacy-v21): sel_prod_b3_25 + vote22_replace3_cold (size > 20)
      - "v2.0" (--legacy-v2): LSTM∩xLSTM + AG-hi blind-spot
      - "v1.0" (--legacy-v1): Elite weighted-vote
    """
    # Match today's pools to elite strategies (strip suffix)
    elite_pools: Dict[str, List[int]] = {}
    elite_weights: Dict[str, float] = {}
    elite_max_rate: Dict[str, float] = {}
    for full_method, info in elite.items():
        key = _strip_suffix(full_method)
        if key in today_pools:
            elite_pools[key] = today_pools[key]
            elite_weights[key] = info["weight"]
            elite_max_rate[key] = info["max_rate"]

    # Weighted vote (legacy v1.0 diagnostics)
    vote: Counter[int] = Counter()
    freq: Counter[int] = Counter()
    for strat, pool in elite_pools.items():
        w = elite_weights[strat]
        for n in pool:
            vote[n] += w
            freq[n] += 1

    n_elites = len(elite_pools)
    ranked = sorted(vote.items(), key=lambda x: (-x[1], -freq[x[0]], x[0]))
    top20_weighted = sorted(n for n, _ in ranked[:20])

    bonf, strict, e54_top20 = load_e54_pools(target_date)
    if not bonf and not e54_top20:
        bonf, strict, e54_top20 = _parse_e54_md(target_date)

    # v1.0 legacy
    top55_strats = [k for k, w in elite_weights.items() if w >= 3.0]
    if top55_strats:
        sets = [set(elite_pools[k]) for k in top55_strats]
        inter55 = set.intersection(*sets) if sets else set()
    else:
        inter55 = set()

    legacy_main_set = set(inter55)
    for n in bonf or []:
        if len(legacy_main_set) >= 20:
            break
        legacy_main_set.add(n)
    if len(legacy_main_set) < 20:
        for n, _ in ranked:
            if len(legacy_main_set) >= 20:
                break
            legacy_main_set.add(n)
    legacy_main_top20 = (
        sorted(legacy_main_set)[:20]
        if len(legacy_main_set) >= 20
        else sorted(legacy_main_set)
    )
    legacy_hedge_top20 = top20_weighted
    legacy_core = sorted(set(legacy_main_top20) & set(legacy_hedge_top20))

    # Source tops
    lstm_top = load_lstm_top(target_date)
    xlstm_top = load_xlstm_top(target_date)
    ag_hi_top = load_ag_high_quantile_top(target_date)
    legacy_ranked_numbers = [n for n, _ in ranked]

    # v2.0 layered
    v20_layered = None
    if lstm_top and xlstm_top and ag_hi_top:
        v20_layered = build_layered_pools(
            lstm_top=lstm_top,
            xlstm_top=xlstm_top,
            ag_hi_top=ag_hi_top,
            bonferroni=bonf or [],
            legacy_ranked_numbers=legacy_ranked_numbers,
        )

    # v2.1 SOTA
    v21_sota = build_sota_pools(target_date)

    # v2.2 (no filter)
    v22 = build_v22_pools(target_date)

    # v2.3 (v2.2 + anti-overfit)
    v23 = build_v23_pools(target_date, enable_anti_overfit=anti_overfit)

    # v2.4 (default): LSTM 7-pool consensus + top5_vote20
    v24 = build_v24_pools(target_date)

    # Choose output by mode, with automatic degradation
    if mode == "v2.4" and v24 and v24.get("pool_a_main"):
        version = "2.4"
        main_top20 = v24["pool_a_main"]
        hedge_top20 = v24["pool_b_hedge"]
        core = v24["pool_c_consensus"]
        active_layered = v24
    elif mode in ("v2.3", "v2.4") and v23 and v23.get("pool_a_main"):
        version = "2.3"
        main_top20 = v23["pool_a_main"]
        hedge_top20 = v23["pool_b_hedge"]
        core = v23["pool_c_consensus"]
        active_layered = v23
    elif mode in ("v2.2", "v2.3", "v2.4") and v22 and v22.get("pool_a_main"):
        version = "2.2"
        main_top20 = v22["pool_a_main"]
        hedge_top20 = v22["pool_b_hedge"]
        core = v22["pool_c_consensus"]
        active_layered = v22
    elif (
        mode in ("v2.1", "v2.2", "v2.3", "v2.4")
        and v21_sota
        and v21_sota.get("pool_a_main")
    ):
        version = "2.1"
        main_top20 = v21_sota["pool_a_main"]
        hedge_top20 = v21_sota["pool_b_hedge"]
        core = v21_sota["pool_c_consensus"]
        active_layered = v21_sota
    elif mode in ("v2.0", "v2.1", "v2.2", "v2.3", "v2.4") and v20_layered:
        version = "2.0"
        main_top20 = v20_layered["pool_a_main"]
        hedge_top20 = v20_layered["pool_b_hedge"]
        core = v20_layered["pool_c_core"]
        active_layered = v20_layered
    else:
        version = "1.0"
        main_top20 = legacy_main_top20
        hedge_top20 = legacy_hedge_top20
        core = legacy_core
        active_layered = None

    return {
        "date": target_date,
        "version": version,
        "mode_requested": mode,
        "anti_overfit_requested": anti_overfit,
        "n_elite_strategies": n_elites,
        "elite_max_rates": dict(sorted(elite_max_rate.items(), key=lambda x: -x[1])),
        "elite_weights": elite_weights,
        "top55_strats": top55_strats,
        "intersection_55pct": sorted(inter55),
        "e54_bonferroni": bonf,
        "e54_top20": e54_top20,
        "main_top20": main_top20,
        "hedge_top20": hedge_top20,
        "core": core,
        "layered": active_layered,
        "v24": v24,
        "v23": v23,
        "v22": v22,
        "v21_sota": v21_sota,
        "v20_layered": v20_layered,
        "lstm_top25": lstm_top,
        "xlstm_top25": xlstm_top,
        "ag_hi_top25": ag_hi_top,
        "legacy_main_top20": legacy_main_top20,
        "legacy_hedge_top20": legacy_hedge_top20,
        "legacy_core": legacy_core,
        "ranked_full": [(n, round(s, 2), freq[n], n_elites) for n, s in ranked],
    }


def format_list(nums: List[int]) -> str:
    """Format e.g. [4,8,11] -> '[04, 08, 11]'"""
    return "[" + ", ".join(f"{n:02d}" for n in nums) + "]"


def _fmt_strategy_label(key: str) -> str:
    """Shorten long strategy ids for markdown tables."""
    return key.replace("vote20", "v20").replace("_", "·")


def _fmt_mean(res: Optional[dict], default: str = "—") -> str:
    if not res:
        return default
    return f"{res['mean']:.2f}"


def _fmt_count(res: Optional[dict], key: str, default: str = "—") -> str:
    if not res:
        return default
    return str(res.get(key, default))


def _binom_tail_ge(p: float, threshold: int, n: int = 20) -> float:
    """P(hits >= threshold) for a size-n pool whose numbers each hit w.p. ``p``.

    E152: at the null p=0.25 hits are Hypergeom(80, 20, n), not Binomial(n, p):
    a draw has exactly 20 numbers, so the binomial overstated P(>=12) ninefold
    (0.0009 vs 1.0e-4). For p != 0.25 there is no exact model of a pool that
    beats the draw, so the binomial stays a labelled what-if.
    """
    from math import comb

    if abs(p - 0.25) < 1e-12:
        total = comb(80, 20)
        return (
            sum(
                comb(n, k) * comb(80 - n, 20 - k)
                for k in range(threshold, min(n, 20) + 1)
            )
            / total
        )
    return sum(
        comb(n, k) * (p**k) * ((1 - p) ** (n - k)) for k in range(threshold, n + 1)
    )


def _random_baseline_row(n_days: int, size: int = 20) -> str:
    """Expected counts of >=8..>=12 days for a random size-20 pool over n_days (E152).

    The old row was a hard-coded 1.4 / 0.36 / ... that matched no window length.
    """
    cells = [f"{n_days * _binom_tail_ge(0.25, t, size):.2f}" for t in (8, 9, 10, 11)]
    cells.append(f"{n_days * _binom_tail_ge(0.25, 12, size):.3f}")
    return (
        f"| 随机基线 (n={n_days} 天期望) | {size} | 5.00 | "
        + " | ".join(cells)
        + " | — |"
    )


def render_headline_md(rec: dict) -> str:
    """Render the markdown headline section.

    v2.3: v2.2 foundation + anti-overfit filter (removes common suspects dead numbers)
    v2.2: highest-rate size<=20 pools + complementary hedge
    v2.1: sel_prod + vote family (size 25/22)
    v2.0: LSTM∩xLSTM + AG-hi blind-spot
    v1.0: Elite weighted-vote
    """
    lines: List[str] = []
    date = rec["date"]
    version = rec.get("version", "1.0")
    is_v24 = version == "2.4"
    is_v23 = version == "2.3"
    is_v22 = version == "2.2"
    is_v21 = version == "2.1"
    is_v20 = version == "2.0"

    lines.append(HEADLINE_MARKER_BEGIN)
    if is_v24:
        lines.append(f"# 🎯 KL8 v2.4 头版推荐 — {date}")
    else:
        lines.append(f"# 🏆 今日头版推荐 — {date}")
    lines.append("")

    # Header
    if is_v24:
        lay = rec.get("layered") or {}
        bt = lay.get("backtest", {})
        res_a = bt.get("A_consensus")
        res_v23 = bt.get("v23_anti_overfit")
        eval_range = lay.get("eval_range") or []
        eval_desc = (
            f"{lay.get('n_eval_days', 0)} 天 walk-forward ({eval_range[0]} ~ {eval_range[-1]})"
            if len(eval_range) == 2
            else "暂无足够 walk-forward 样本"
        )
        v23_desc = (
            f"已落盘样本 n={res_v23['n']}, mean {_fmt_mean(res_v23)}, ≥10={res_v23.get('ge10', 0)}"
            if res_v23
            else "短窗参数不再作为默认"
        )
        lift_desc = f"mean **{res_a['mean']:.2f}/20**" if res_a else "今日可生成"
        lines.append("**方法**: LSTM 7-池 consensus + top5_vote20 + 多池实证回测  ")
        lines.append(f"**回测**: {eval_desc}  ")
        lines.append(f"**核心发现**: v2.3 anti-overfit 不再作为默认 ({v23_desc})  ")
        lines.append(f"**新策略**: 不过滤, 直接 LSTM 多池硬投票, {lift_desc}")
        lines.append("")
    elif is_v23:
        lay = rec.get("layered") or {}
        removed = lay.get("anti_overfit_removed", [])
        added = lay.get("anti_overfit_added", [])
        n_hist = lay.get("anti_overfit_n_hist_days", 0)
        lines.append("**方法**: Elite Strategy Consensus (v2.3 anti-overfit 过滤)  ")
        lines.append(
            f"**数据**: v2.2 最强池 (`{lay.get('pool_a_key', V22_POOL_A_KEY)}` + "
            f"`{lay.get('pool_b_key', V22_POOL_B_KEY)}`) + 过去 {n_hist} 天 **anti-overfit filter**"
        )
        lines.append("")
        lines.append(
            "> **v2.3 核心改进** (基于用户观察: 73/77 每天都在池里, 不合理):\n"
            f"> 1. 统计过去 {V23_LOOKBACK_DAYS} 天每号的**推荐频率 r** 和**实际中奖频率 h**;\n"
            f"> 2. 识别今日 A 池中 r ≥ {V23_OVERFIT_THRESHOLD} 且 (r-h) 最大的 top-{V23_MAX_SWAP} 常客死号;\n"
            "> 3. 用今日 LSTM 投票 rank 中**池外 + 非常客死号**补充;\n"
            "> 4. B 池保持不动 (实证: 过滤 B 反而降低命中率);\n"
            f"> 5. **实证**: A 均 6.00 → **6.80** (+4pp), A∪B 均 8.00 → **8.40** (+0.40)。"
        )
        lines.append("")
        if removed:
            lines.append(
                f"> 🔥 **本次过滤**: 移除常客死号 `{format_list(removed)}` → 换入 `{format_list(added)}`"
            )
            lines.append("")
    elif is_v22:
        lay = rec.get("layered") or {}
        lines.append("**方法**: Elite Strategy Consensus (v2.2 命中率优先 + size≤20)  ")
        lines.append(
            "**数据**: 8 天实证回测驱动, size≤20 硬约束 — "
            f"A = `{lay.get('pool_a_key', V22_POOL_A_KEY)}` (8天 29.4%) + "
            f"B = `{lay.get('pool_b_key', V22_POOL_B_KEY)}` (8天 28.7%)"
        )
        lines.append("")
        lines.append(
            "> ⚠️ v2.2 未解决 common suspect 过拟合问题 (号 73 每日在池但中奖 0/8), 已被 v2.3 取代。"
        )
        lines.append("")
    elif is_v21:
        lines.append(
            "**方法**: Elite Strategy Consensus (v2.1) [deprecated, size>20]  "
        )
        lines.append("")
    elif is_v20:
        lines.append("**方法**: Elite Strategy Consensus (v2.0) [deprecated]  ")
        lines.append("")
    else:
        lines.append("**方法**: Elite Strategy Consensus (v1.0 legacy)  ")
        lines.append("")

    # ── Render v2.4 pools ───────────────────────────────────────────────
    if is_v24:
        lay = rec.get("layered") or {}
        votes = lay.get("pool_a_votes", {})
        breakdown = lay.get("pool_a_breakdown", {})
        bt = lay.get("backtest", {})
        res_a = bt.get("A_consensus")
        res_b = bt.get("B_top5")
        res_c = bt.get("C_intersection")
        res_u = bt.get("AuB_union")
        res_v23 = bt.get("v23_anti_overfit")
        eval_range = lay.get("eval_range") or []
        eval_title = (
            f"{lay.get('n_eval_days', 0)} 天 walk-forward 回测 ({eval_range[0]} ~ {eval_range[-1]})"
            if len(eval_range) == 2
            else "walk-forward 回测"
        )

        lines.append("## ⭐ 池 A — 主推 (LSTM 7-池 consensus, 20 号)")
        lines.append("")
        lines.append("```")
        lines.append(format_list(rec["main_top20"]))
        lines.append("```")
        lines.append("")

        lines.append("### 各号被多少 LSTM 池推荐")
        lines.append("")
        lines.append("| 号 | 票数/7 | 来源 |")
        lines.append("|---:|:---:|---|")
        for n in sorted(rec["main_top20"], key=lambda x: (-int(votes.get(x, 0)), x)):
            sources = ", ".join(_fmt_strategy_label(k) for k in breakdown.get(n, []))
            lines.append(f"| **{n:02d}** | {int(votes.get(n, 0))}/7 | {sources} |")
        lines.append("")

        b_mean = _fmt_mean(res_b)
        lines.append(f"## 🛡️ 池 B — 对冲 (`{V24_POOL_B_KEY}`, 单池强基线 mean={b_mean})")
        lines.append("")
        lines.append("```")
        lines.append(format_list(rec["hedge_top20"]))
        lines.append("```")
        lines.append("")

        lines.append(f"## 🔒 池 C — 双池共识 A∩B ({len(rec['core'])} 号)")
        lines.append("")
        lines.append("```")
        lines.append(format_list(rec["core"]))
        lines.append("```")
        lines.append("")

        union = lay.get("pool_union", [])
        a_only = lay.get("a_only", [])
        b_only = lay.get("b_only", [])
        lines.append(f"## 🌐 池 A∪B ({len(union)} 号, 尾部覆盖)")
        lines.append("")
        lines.append("```")
        lines.append(format_list(union))
        lines.append("```")
        lines.append("")
        lines.append(f"- **仅 A 推 ({len(a_only)})**: `{format_list(a_only)}`")
        lines.append(f"- **仅 B 推 ({len(b_only)})**: `{format_list(b_only)}`")
        lines.append("")

        if res_a or res_b or res_u:
            lines.append(f"## 📊 {eval_title}")
            lines.append("")
            lines.append("| 池 | size | mean | ≥8 | ≥9 | ≥10 | ≥11 | ≥12 | max |")
            lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            lines.append(
                f"| **A (LSTM 7-池 consensus)** | 20 | **{_fmt_mean(res_a)}** | "
                f"{_fmt_count(res_a, 'ge8')} | {_fmt_count(res_a, 'ge9')} | "
                f"{_fmt_count(res_a, 'ge10')} | {_fmt_count(res_a, 'ge11')} | "
                f"**{_fmt_count(res_a, 'ge12')}** | {_fmt_count(res_a, 'max')} |"
            )
            lines.append(
                f"| **B (`{V24_POOL_B_KEY}`)** | 20 | {_fmt_mean(res_b)} | "
                f"{_fmt_count(res_b, 'ge8')} | {_fmt_count(res_b, 'ge9')} | "
                f"{_fmt_count(res_b, 'ge10')} | {_fmt_count(res_b, 'ge11')} | "
                f"{_fmt_count(res_b, 'ge12')} | {_fmt_count(res_b, 'max')} |"
            )
            lines.append(
                f"| C (A∩B 共识) | ~{len(rec['core'])} | {_fmt_mean(res_c)} | "
                f"{_fmt_count(res_c, 'ge8')} | {_fmt_count(res_c, 'ge9')} | "
                f"{_fmt_count(res_c, 'ge10')} | {_fmt_count(res_c, 'ge11')} | "
                f"{_fmt_count(res_c, 'ge12')} | {_fmt_count(res_c, 'max')} |"
            )
            lines.append(
                f"| **A∪B (并集)** | {len(union)} | **{_fmt_mean(res_u)}** | "
                f"{_fmt_count(res_u, 'ge8')} | {_fmt_count(res_u, 'ge9')} | "
                f"**{_fmt_count(res_u, 'ge10')}** | {_fmt_count(res_u, 'ge11')} | "
                f"{_fmt_count(res_u, 'ge12')} | **{_fmt_count(res_u, 'max')}** |"
            )
            if res_v23:
                lines.append(
                    f"| ⚠️ v2.3 池 A (anti-overfit) | 20 | {_fmt_mean(res_v23)} | "
                    f"{_fmt_count(res_v23, 'ge8')} | {_fmt_count(res_v23, 'ge9')} | "
                    f"{_fmt_count(res_v23, 'ge10')} | {_fmt_count(res_v23, 'ge11')} | "
                    f"{_fmt_count(res_v23, 'ge12')} | {_fmt_count(res_v23, 'max')} |"
                )
            lines.append(_random_baseline_row(int((res_a or {}).get("n", 0) or 0)))
            lines.append("")

        lines.append("## 🎯 命中 ≥12 的统计上限分析")
        lines.append("")
        lines.append(
            "| 单号命中率 q | E[X] | P(X≥10) | P(X≥11) | P(X≥12) | 平均 N 天 1 次 |"
        )
        lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
        for q in [0.25, 0.275, 0.30, 0.35, 0.40, 0.50, 0.60]:
            p10 = _binom_tail_ge(q, 10)
            p11 = _binom_tail_ge(q, 11)
            p12 = _binom_tail_ge(q, 12)
            n_per = round(1 / p12) if p12 > 0 else "∞"
            lines.append(
                f"| {q:.3f} | {20 * q:.1f} | {p10:.4f} | {p11:.4f} | **{p12:.4f}** | **{n_per}** |"
            )
        lines.append("")

    # ── Render v2.3 pools ───────────────────────────────────────────────
    elif is_v23 or is_v22:
        lay = rec.get("layered") or {}
        key_a = lay.get("pool_a_key", V22_POOL_A_KEY)
        key_b = lay.get("pool_b_key", V22_POOL_B_KEY)
        size_a = lay.get("pool_a_size", len(rec["main_top20"]))
        size_b = lay.get("pool_b_size", len(rec["hedge_top20"]))

        lines.append(f"## ⭐ 池 A — 主推 (最高命中率 {size_a} 号)")
        lines.append("")
        if is_v23:
            lines.append(
                f"> SOTA 池: `{key_a}` (v2.2 的 8 天 29.4%) **+ v2.3 anti-overfit 过滤**"
            )
        else:
            lines.append(
                f"> SOTA 池: `{key_a}` — 8 天实证 **29.4%** 命中率 (size=20 级冠军)"
            )
        lines.append("")
        lines.append("```")
        lines.append(format_list(rec["main_top20"]))
        lines.append("```")
        lines.append("")

        # v2.3 specific: show what changed vs v2.2 raw
        if is_v23 and lay.get("anti_overfit_removed"):
            orig_a = lay.get("pool_a_original", [])
            removed = lay.get("anti_overfit_removed", [])
            added = lay.get("anti_overfit_added", [])
            lines.append(f"> **过滤前 (v2.2 原池)**: `{format_list(orig_a)}`")
            lines.append("")
            lines.append(
                f"> **移除常客死号 ({len(removed)})**: `{format_list(removed)}`"
            )
            lines.append(
                f"> **补充 LSTM rank 池外号 ({len(added)})**: `{format_list(added)}`"
            )
            lines.append("")
            # Show each removed number's overfit profile
            cands = lay.get("anti_overfit_candidates", [])
            n_hist = lay.get("anti_overfit_n_hist_days", 0)
            cand_by_n = {c["number"]: c for c in cands}
            if removed:
                lines.append(
                    "| 移除号 | 推荐频率 r (过去7天) | 中奖频率 h | 过拟合强度 (r-h) |"
                )
                lines.append("|---:|:---:|:---:|:---:|")
                for n in removed:
                    c = cand_by_n.get(n)
                    if c:
                        lines.append(
                            f"| **{n:02d}** | {c['r']:.2f} ({int(c['r'] * n_hist)}/{n_hist} 天) "
                            f"| {c['h']:.2f} ({int(c['h'] * n_hist)}/{n_hist} 天) | **{c['overfit']:.2f}** |"
                        )
                lines.append("")

        if rec["hedge_top20"]:
            lines.append(f"## 🛡️ 池 B — 对冲 (互补 {size_b} 号)")
            lines.append("")
            lines.append(
                f"> SOTA 池: `{key_b}` — 8 天实证 28.7%, 不应用过滤 (过滤 B 实证降低命中)"
            )
            lines.append("")
            lines.append("```")
            lines.append(format_list(rec["hedge_top20"]))
            lines.append("```")
            lines.append("")

        consensus_n = lay.get("consensus_size", len(rec["core"]))
        if rec["core"]:
            lines.append(f"## 🔒 池 C — 双池共识 ({consensus_n} 号)")
            lines.append("")
            if is_v23:
                lines.append("> (过滤后 A) ∩ B — 两池同推, 排除常客死号后的高置信骨架")
            else:
                lines.append("> A ∩ B — 两个最强 size≤20 池同推的号")
            lines.append("")
            lines.append("```")
            lines.append(format_list(rec["core"]))
            lines.append("```")
            lines.append("")
        else:
            lines.append("## 🔒 池 C — 双池共识")
            lines.append("_A/B 无交集 — 建议仅以 A 池为准_")
            lines.append("")

        a_only = lay.get("a_only", [])
        b_only = lay.get("b_only", [])
        lines.append("## 📊 A / B 互补诊断")
        lines.append("")
        lines.append(f"- **A ∩ B** → 池 C ({consensus_n} 号)")
        lines.append(f"- **A ∪ B** = {lay.get('union_size', 0)} 号 (全部候选)")
        lines.append(f"- **仅 A 推**: `{format_list(a_only)}` ({len(a_only)} 号)")
        lines.append(f"- **仅 B 推**: `{format_list(b_only)}` ({len(b_only)} 号)")
        lines.append("")
        if len(a_only) == 0 or len(b_only) == 0:
            lines.append("> ⚠️ **警告**: A/B 有一方是另一方子集, 对冲失效。")
        elif consensus_n < 8:
            lines.append(f"> ⚠️ **警告**: A ∩ B 仅 {consensus_n} 号偏少, 两池差异过大。")
        else:
            lines.append(
                f"> ✅ **健康**: A 独推 {len(a_only)}, B 独推 {len(b_only)}, 共识 {consensus_n} — 良好互补。"
            )
        lines.append("")

        # v2.3 evidence section
        if is_v23:
            lines.append("## 📈 v2.3 anti-overfit 实证 (5 天 walk-forward)")
            lines.append("")
            lines.append("| 配置 | A 池均值 | 提升 | 每日命中 |")
            lines.append("|---|:---:|:---:|---|")
            lines.append("| v2.2 原池 (无过滤) | 6.00/20 | — | [6, 8, 3, 5, 8] |")
            lines.append(
                "| v2.3 保守 (max=3, th=0.9) | 6.60/20 | +0.60 | [7, 9, 4, 5, 8] |"
            )
            lines.append(
                "| **v2.3 最优 (max=5, th=0.8)** | **6.80/20** | **+0.80 = +4pp** | [8, 9, 4, 6, 7] |"
            )
            lines.append("")
            lines.append("| 号码 | 过去 8 天在 A∪B 池次数 | 实际中奖次数 | 状态 |")
            lines.append("|:---:|:---:|:---:|---|")
            lines.append("| **73** | 8/8 | **0/8** | 🔴 死号, v2.3 强制移除 |")
            lines.append("| **04** | 8/8 | 1/8 | ⚠️ 严重过拟合 |")
            lines.append("| **11** | 8/8 | 1/8 | ⚠️ 严重过拟合 |")
            lines.append("| **23** | 8/8 | 1/8 | ⚠️ 严重过拟合 |")
            lines.append("| **62** | 8/8 | 1/8 | ⚠️ 严重过拟合 |")
            lines.append("| 50 | 8/8 | 2/8 | 边界 (基线期望 = 2) |")
            lines.append("| 77 | 8/8 | 3/8 | ✅ 正常 (符合基线) |")
            lines.append("")
    # v2.1 / v2.0 / v1.0 (fallback render, simplified)
    elif is_v21 or is_v20:
        lines.append(f"## ⭐ 池 A — 主推 ({len(rec['main_top20'])} 号)")
        lines.append("```")
        lines.append(format_list(rec["main_top20"]))
        lines.append("```")
        lines.append("")
        if rec["hedge_top20"]:
            lines.append(f"## 🛡️ 池 B — 对冲 ({len(rec['hedge_top20'])} 号)")
            lines.append("```")
            lines.append(format_list(rec["hedge_top20"]))
            lines.append("```")
            lines.append("")
        if rec["core"]:
            lines.append(f"## 🔒 池 C — 共识 ({len(rec['core'])} 号)")
            lines.append("```")
            lines.append(format_list(rec["core"]))
            lines.append("```")
            lines.append("")
    else:
        lines.append("## 🎯 主推")
        lines.append("```")
        lines.append(format_list(rec["main_top20"]))
        lines.append("```")
        lines.append("")
        lines.append("## 🛡️ 对冲")
        lines.append("```")
        lines.append(format_list(rec["hedge_top20"]))
        lines.append("```")
        lines.append("")
        if rec["core"]:
            lines.append(f"## 🔑 共识 ({len(rec['core'])} 号)")
            lines.append("```")
            lines.append(format_list(rec["core"]))
            lines.append("```")
            lines.append("")

    # 入选只看历史上任意单日的最高命中率 (事后筛选), 不是稳定性或可靠性的证据。
    lines.append("## 📜 历史单日曾 ≥50% 的策略 (事后筛选, 不代表稳定性)")
    lines.append("")
    lines.append("| 策略 | 历史最大命中 | 权重 |")
    lines.append("|---|---:|---:|")
    for strat, max_r in rec["elite_max_rates"].items():
        w = rec["elite_weights"].get(strat, 0)
        lines.append(f"| `{strat}` | {max_r:.1f}% | {w:.1f} |")
    lines.append("")

    # Source pool transparency
    lines.append("## 🔬 原始信号源 Top-15 (诊断)")
    lines.append("")
    lines.append("| 源 | Top-15 |")
    lines.append("|---|---|")
    lines.append(f"| LSTM vote | `{format_list(rec['lstm_top25'][:15])}` |")
    lines.append(f"| xLSTM vote | `{format_list(rec['xlstm_top25'][:15])}` |")
    lines.append(f"| AG q0.5-0.8+mean | `{format_list(rec['ag_hi_top25'][:15])}` |")
    if rec.get("e54_bonferroni"):
        lines.append(
            f"| E54 Bonferroni | `{format_list(rec['e54_bonferroni'][:15])}` |"
        )
    lines.append("")

    lines.append("## 💡 说明")
    lines.append("")
    if is_v24:
        # P(≥12) 用 80 选 20 的超几何精确值 (_binom_tail_ge 在 p=0.25 时走超几何分支),
        # 与选号方式和回测均值无关; 回测均值不是已证实的单号命中率, 不能代入二项分布。
        p12 = _binom_tail_ge(0.25, 12)
        lines.append(
            "- **v2.4 结论**: 默认禁用 v2.3 短窗 anti-overfit, 改用 LSTM 多池硬投票 consensus。"
        )
        lines.append(
            f"- **P(≥12) 精确值**: 任意 20 号池在 80 选 20 的均匀开奖下 P(≥12) = {p12:.4%} (超几何), "
            f"平均约 {round(1 / p12)} 期 1 次, 与选号方式无关。"
        )
        lines.append(
            "- **执行建议**: 稳健单注用池 A 或池 B; 追尾部覆盖用 A∪B; 池 C 是高共识骨架但 size 较小。"
        )
        lines.append("- **不做的事**: 不再把 5-7 天短窗口过滤参数作为默认头版策略。")
    elif is_v23:
        lines.append(
            "- **v2.3 假设**: LSTM 模型有**稳定偏好号**, 反复推荐但这些号的实际中奖率不匹配 → 存在过拟合"
        )
        lines.append(
            f"- **检测方法**: 对每号计算 r = 过去 {V23_LOOKBACK_DAYS} 天在池中的频率, h = 实际中奖频率;"
            f" r ≥ {V23_OVERFIT_THRESHOLD} 且 (r - h) 最大者 = 常客死号"
        )
        lines.append(
            f"- **替换策略**: 最多替换 {V23_MAX_SWAP} 号, 补充号从今日 LSTM 投票 rank 池外取 (且自身非死号)"
        )
        lines.append(
            "- **为什么只过滤 A**: 实证 A+B 都过滤时 A∪B 均值降到 7.40; 只过滤 A 时升到 8.40。B (vote-family) 本身已有好的号码 rotation"
        )
        lines.append(
            "- **执行建议**: "
            "(a) 最稳单注: 池 A (20 号, 已剔除死号); "
            "(b) 标准两注: A + B (A∪B ~25 号, 死号释放为 rotating 号); "
            "(c) 9/10 球小注: 池 C (过滤后的双池共识)"
        )
    elif is_v22:
        lines.append(
            "- **v2.2** (deprecated by v2.3): size≤20 但未解决 common suspect 过拟合。"
        )
    elif is_v21:
        lines.append("- **v2.1** (deprecated): size 25/22 超约束。")
    elif is_v20:
        lines.append("- **v2.0** (deprecated): AG 融合伤害命中率。")
    else:
        lines.append("- **v1.0 legacy**: elite 加权投票。")
    lines.append("")
    lines.append(HEADLINE_MARKER_END)
    lines.append("")
    return "\n".join(lines)


def consenous_n_fmt(n: int) -> str:
    """Deprecated helper (kept for back-compat, no longer used)."""
    return f"{n} 号"


def write_standalone(out_dir: Path, md: str) -> Path:
    p = out_dir / "ELITE_HEADLINE.md"
    p.write_text(md, encoding="utf-8")
    return p


def write_v24_standalone(out_dir: Path, md: str, rec: dict) -> Optional[Path]:
    """Keep the dedicated V24_HEADLINE.md artifact in sync with the default headline."""
    if rec.get("version") != "2.4":
        return None
    p = out_dir / "V24_HEADLINE.md"
    p.write_text(md, encoding="utf-8")
    return p


def write_recommendation_json(out_dir: Path, rec: dict) -> Path:
    p = out_dir / "elite_headline.json"
    # strip ranked_full to reduce size
    minimal = {k: v for k, v in rec.items() if k != "ranked_full"}
    minimal["ranked_top25"] = rec["ranked_full"][:25]
    p.write_text(json.dumps(minimal, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def write_v24_headline_json(out_dir: Path, rec: dict) -> Optional[Path]:
    """Write the v24-specific compatibility JSON when v2.4 is active."""
    if rec.get("version") != "2.4":
        return None
    lay = rec.get("layered") or {}
    p = out_dir / "v24_headline.json"
    payload = {
        "date": rec["date"],
        "version": "2.4",
        "pool_a_consensus": rec["main_top20"],
        "pool_a_votes": lay.get("pool_a_votes", {}),
        "pool_b_top5": rec["hedge_top20"],
        "pool_c_intersection": rec["core"],
        "pool_union": lay.get("pool_union", []),
        "a_only": lay.get("a_only", []),
        "b_only": lay.get("b_only", []),
        "backtest_window": lay.get("eval_range", []),
        "n_eval_days": lay.get("n_eval_days", 0),
        "backtest": lay.get("backtest", {}),
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def prepend_to_report(report_path: Path, headline: str) -> bool:
    """Prepend the headline section to the top of PRECISION_REPORT.md (idempotent)."""
    if not report_path.exists():
        return False
    original = report_path.read_text(encoding="utf-8")
    # Remove any existing headline section first (idempotent)
    if HEADLINE_MARKER_BEGIN in original and HEADLINE_MARKER_END in original:
        original = re.sub(
            re.escape(HEADLINE_MARKER_BEGIN)
            + r".*?"
            + re.escape(HEADLINE_MARKER_END)
            + r"\n*",
            "",
            original,
            flags=re.DOTALL,
        )
    new_text = headline + "\n" + original
    report_path.write_text(new_text, encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="Target date (YYYY-MM-DD)")
    ap.add_argument("--dry-run", action="store_true", help="Print only, no write")
    ap.add_argument(
        "--no-prepend", action="store_true", help="Don't prepend to PRECISION_REPORT.md"
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="Min historical max hit rate to qualify as elite (default 50.0)",
    )
    ap.add_argument(
        "--no-anti-overfit",
        action="store_true",
        help="Disable v2.3 anti-overfit filter; only applies with --legacy-v23",
    )
    ap.add_argument(
        "--legacy-v23",
        action="store_true",
        help="Use v2.3 (v2.2 hi-rate pools + anti-overfit filter)",
    )
    ap.add_argument(
        "--legacy-v22",
        action="store_true",
        help="Use v2.2 (size≤20 hi-rate, no anti-overfit filter)",
    )
    ap.add_argument(
        "--legacy-v21",
        action="store_true",
        help="Use v2.1 (sel_prod 25 + vote 22, size > 20)",
    )
    ap.add_argument(
        "--legacy-v2",
        action="store_true",
        help="Use v2.0 (LSTM∩xLSTM + AG-hi blind-spot)",
    )
    ap.add_argument(
        "--legacy-v1", action="store_true", help="Use v1.0 (Elite weighted-vote only)"
    )
    args = ap.parse_args()

    global ELITE_HIT_RATE_THRESHOLD  # noqa
    ELITE_HIT_RATE_THRESHOLD = args.threshold  # type: ignore

    out_dir = FORECAST_ROOT / args.date
    if not out_dir.exists():
        print(f"ERROR: target dir missing: {out_dir}", file=sys.stderr)
        sys.exit(1)

    print("[elite-headline] scanning YESTERDAY_HITS history ...")
    history = parse_yesterday_hits(FORECAST_ROOT)
    elite = identify_elite(history)
    print(
        f"[elite-headline] found {len(elite)} elite strategies (max rate ≥ {ELITE_HIT_RATE_THRESHOLD}%)"
    )
    if not elite:
        print("[elite-headline] no elite strategies found; skipping.", file=sys.stderr)
        sys.exit(0)

    print(f"[elite-headline] loading today's pools for {args.date} ...")
    try:
        today_pools = load_today_candidates(args.date)
    except FileNotFoundError as e:
        print(f"[elite-headline] {e}", file=sys.stderr)
        sys.exit(1)
    print(f"[elite-headline] loaded {len(today_pools)} candidate pools")

    if args.legacy_v1:
        mode = "v1.0"
    elif args.legacy_v2:
        mode = "v2.0"
    elif args.legacy_v21:
        mode = "v2.1"
    elif args.legacy_v22:
        mode = "v2.2"
    elif args.legacy_v23 or args.no_anti_overfit:
        mode = "v2.3"
    else:
        mode = "v2.4"

    anti_overfit = not args.no_anti_overfit

    rec = build_recommendation(
        args.date,
        elite,
        today_pools,
        layered=not args.legacy_v1,
        mode=mode,
        anti_overfit=anti_overfit,
    )
    active_version = rec.get("version", "1.0")
    print(
        f"[elite-headline] requested mode: {mode} | active version: {active_version} | anti_overfit: {anti_overfit}"
    )
    print(
        f"[elite-headline] {rec['n_elite_strategies']} elite strategies present today"
    )
    lay = rec.get("layered") or {}
    if active_version == "2.4":
        bt = lay.get("backtest", {})
        print(
            f"[elite-headline] POOL A (v2.4 LSTM 7-pool consensus): {format_list(rec['main_top20'])}"
        )
        print(
            f"[elite-headline] POOL B (v2.4 {lay.get('pool_b_key', '')}): {format_list(rec['hedge_top20'])}"
        )
        print(
            f"[elite-headline] POOL C (A∩B {lay.get('consensus_size', '?')}): {format_list(rec['core'])}"
        )
        print(
            f"[elite-headline]    A∪B = {lay.get('union_size', 0)} 号; 仅A={len(lay.get('a_only', []))}; 仅B={len(lay.get('b_only', []))}"
        )
        res_a = bt.get("A_consensus")
        res_b = bt.get("B_top5")
        res_u = bt.get("AuB_union")
        if res_a and res_b and res_u:
            print(
                f"[elite-headline]    backtest: A mean={res_a['mean']:.2f}, "
                f"B mean={res_b['mean']:.2f}, A∪B mean={res_u['mean']:.2f}"
            )
    elif active_version == "2.3":
        print(
            f"[elite-headline] POOL A (主推 {lay.get('pool_a_size', '?')}, 过滤后) [{lay.get('pool_a_key', '')}]: {format_list(rec['main_top20'])}"
        )
        removed = lay.get("anti_overfit_removed", [])
        added = lay.get("anti_overfit_added", [])
        if removed:
            print(
                f"[elite-headline]    🔥 anti-overfit: 移除 {format_list(removed)} → 换入 {format_list(added)} (过去 {lay.get('anti_overfit_n_hist_days', 0)} 天统计)"
            )
        else:
            print(
                f"[elite-headline]    (anti-overfit: 无需过滤; 过去 {lay.get('anti_overfit_n_hist_days', 0)} 天统计内无符合阈值的过拟合号)"
            )
        print(
            f"[elite-headline] POOL B (对冲 {lay.get('pool_b_size', '?')}, 不过滤) [{lay.get('pool_b_key', '')}]: {format_list(rec['hedge_top20'])}"
        )
        print(
            f"[elite-headline] POOL C (双池共识 {lay.get('consensus_size', '?')}): {format_list(rec['core'])}"
        )
        print(
            f"[elite-headline]    A∪B = {lay.get('union_size', 0)} 号; 仅A={len(lay.get('a_only', []))}; 仅B={len(lay.get('b_only', []))}"
        )
    elif active_version == "2.2":
        print(
            f"[elite-headline] POOL A (主推 {lay.get('pool_a_size', '?')}, size≤20) [{lay.get('pool_a_key', '')}]: {format_list(rec['main_top20'])}"
        )
        print(
            f"[elite-headline] POOL B (对冲 {lay.get('pool_b_size', '?')}, size≤20) [{lay.get('pool_b_key', '')}]: {format_list(rec['hedge_top20'])}"
        )
        print(
            f"[elite-headline] POOL C (双池共识 {lay.get('consensus_size', '?')}): {format_list(rec['core'])}"
        )
    elif active_version == "2.1":
        print(
            f"[elite-headline] POOL A (主推 {lay.get('pool_a_size', '?')}) [{lay.get('pool_a_key', '')}]: {format_list(rec['main_top20'])}"
        )
        print(
            f"[elite-headline] POOL B (对冲 {lay.get('pool_b_size', '?')}) [{lay.get('pool_b_key', '')}]: {format_list(rec['hedge_top20'])}"
        )
        print(
            f"[elite-headline] POOL C (双核 {lay.get('consensus_size', '?')}): {format_list(rec['core'])}"
        )
    else:
        print(f"[elite-headline] main_top20: {format_list(rec['main_top20'])}")
        print(f"[elite-headline] hedge_top20: {format_list(rec['hedge_top20'])}")
        print(
            f"[elite-headline] core ({len(rec['core'])}号): {format_list(rec['core'])}"
        )

    md = render_headline_md(rec)

    if args.dry_run:
        print("\n" + "=" * 70)
        print("DRY RUN — Rendered Markdown:")
        print("=" * 70)
        print(md)
        return

    headline_path = write_standalone(out_dir, md)
    v24_md_path = write_v24_standalone(out_dir, md, rec)
    json_path = write_recommendation_json(out_dir, rec)
    print(f"[elite-headline] wrote: {headline_path}")
    if v24_md_path:
        print(f"[elite-headline] wrote: {v24_md_path}")
    print(f"[elite-headline] wrote: {json_path}")
    v24_json_path = write_v24_headline_json(out_dir, rec)
    if v24_json_path:
        print(f"[elite-headline] wrote: {v24_json_path}")

    if not args.no_prepend:
        report = out_dir / "PRECISION_REPORT.md"
        if prepend_to_report(report, md):
            print(f"[elite-headline] prepended headline to: {report}")
        else:
            print("[elite-headline] PRECISION_REPORT.md missing, skipped prepend")


if __name__ == "__main__":
    main()
