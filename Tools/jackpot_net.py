"""Daily page for the E155 layered pick-10 net (``JACKPOT_NET.md``).

The net is 64 frozen pick-10 tickets: eight layers, each a partition of 1..80
into eight tickets, built so that tickets of different layers share at most two
numbers (``experiments/e155_ceiling_net/layers.py``). Playing the first K
layers is 8K tickets per draw.

This page never predicts anything. It prints the frozen tickets, the exact
chance of at least one 10/10 for 1..8 layers, what the same money buys when it
is spent in fewer draws, and how the tickets have scored on the draws since
they were frozen, next to what uniform draws give.

The page also carries the E156 "optimal ten": ten frozen tickets for playing
exactly ten per draw (``experiments/e156_ten_tickets/ten.py``), with six more
that keep the set optimal up to sixteen.

Facts the page leans on (all exact, see E152 / E155 / E156):

* any pick-10 ticket hits 10/10 with probability C(70,10)/C(80,20) =
  1/8,911,711 whatever its numbers;
* the eight tickets of one layer cover 1..80, so their hits always total 20;
* for K layers P(any 10/10) = [8K*C(70,10) - 28K - C(K,2)*33,184] / C(80,20),
  within 4e-8 of the bound 8K/8,911,711 no set of 8K tickets can exceed;
* for 9..16 tickets the least that overlap can waste is C(m,2) + 60*(10m-80)
  draws, reached when every number is on one or two tickets and no two tickets
  share more than one number (not by extending a partition).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = ROOT / "experiments" / "e155_ceiling_net" / "layers_frozen.json"
FROZEN_SHA256 = "3ba51a265d0e56442a00a3129e3463ded3050930b6cc9b8e11a8ffecb57ff650"
TEN_PATH = ROOT / "experiments" / "e156_ten_tickets" / "tickets_frozen.json"
TEN_SHA256 = "77ae2c3b884ae44e277efbd703169aaacb849b573f4fce4b991e65cc0a14cb64"
DATA_FILE = ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = ROOT / "Forecasted" / "kl8"

UNIVERSE = 80
DRAWN = 20
TICKET = 10
PER_LAYER = 8
MAX_LAYERS = 8
TICKET_PRICE = 2
TOTAL_DRAWS = comb(UNIVERSE, DRAWN)
PER_TICKET = comb(UNIVERSE - TICKET, DRAWN - TICKET)
# 16 ticket pairs of two layers share 2 numbers, 48 share 1
CROSS_LAYER_EXCESS = 16 * comb(62, 2) + 48 * comb(61, 1)
DRAWS_PER_YEAR = 351  # 2120 draws in 6.03 years
# 选十 prize table in force since 2025-12-30 (hits -> yuan); the 10/10 prize is
# the advertised 5,000,000 and is shared when the pool runs short (E139).
PRIZES = {10: 5_000_000, 9: 8_000, 8: 720, 7: 80, 6: 5, 5: 3, 0: 2}
PLAYED = (1, 2, 4, 8)  # layer counts shown in the forward table
RECENT = 10


@dataclass(frozen=True)
class Draw:
    issue: int
    date: str
    numbers: frozenset[int]


# ───────────────────────────── frozen tickets ─────────────────────────────


def _load_frozen(path: Path, pinned: str, what: str) -> dict:
    payload = json.loads(Path(path).read_text())
    body = {k: v for k, v in payload.items() if k != "sha256"}
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    if digest != pinned or payload.get("sha256") != pinned:
        raise ValueError(
            f"{path} is not the frozen {what} (sha256 {digest[:12]}…); "
            "frozen tickets are never edited or rebuilt"
        )
    return payload


def load_net(path: Path = FROZEN_PATH) -> dict:
    """Read the frozen layered net and refuse anything but the pinned payload."""
    return _load_frozen(path, FROZEN_SHA256, "E155 net")


def load_ten(path: Path = TEN_PATH) -> dict:
    """Read the frozen optimal ten (E156); same rule."""
    return _load_frozen(path, TEN_SHA256, "E156 ten tickets")


# ───────────────────────────── exact odds ─────────────────────────────


def ticket_pmf() -> dict[int, Fraction]:
    """Hits of one pick-10 ticket: Hypergeometric(80, 20, 10)."""
    return {
        h: Fraction(comb(TICKET, h) * comb(UNIVERSE - TICKET, DRAWN - h), TOTAL_DRAWS)
        for h in range(TICKET + 1)
    }


def tail(at_least: int) -> Fraction:
    """P(one ticket scores at least ``at_least`` hits)."""
    return sum((p for h, p in ticket_pmf().items() if h >= at_least), Fraction(0))


def p_draw(n_layers: int) -> Fraction:
    """P(at least one 10/10 in one draw) when the first ``n_layers`` are played."""
    if not 1 <= n_layers <= MAX_LAYERS:
        raise ValueError(f"n_layers must be 1..{MAX_LAYERS}, got {n_layers}")
    covered = (
        PER_LAYER * n_layers * PER_TICKET
        - comb(PER_LAYER, 2) * n_layers
        - comb(n_layers, 2) * CROSS_LAYER_EXCESS
    )
    return Fraction(covered, TOTAL_DRAWS)


def covered_draws(tickets: list[list[int]]) -> int:
    """Draws containing at least one of ``tickets`` (any overlap pattern):
    inclusion-exclusion over every subset whose union still fits in a draw."""
    sets = [frozenset(t) for t in tickets]
    total = 0

    def extend(start: int, union: frozenset[int], size: int) -> None:
        nonlocal total
        for i in range(start, len(sets)):
            u = union | sets[i]
            if len(u) > DRAWN:
                continue  # no superset fits either
            sign = 1 if size % 2 == 0 else -1
            total += sign * comb(UNIVERSE - len(u), DRAWN - len(u))
            extend(i + 1, u, size + 1)

    extend(0, frozenset(), 0)
    return total


def p_any(tickets: list[list[int]]) -> Fraction:
    """Exact P(at least one of ``tickets`` hits 10/10 in one draw)."""
    return Fraction(covered_draws(tickets), TOTAL_DRAWS)


def random_pair_waste() -> Fraction:
    """Expected draws shared by two independent random tickets: the overlap o
    is Hypergeometric(80, 10, 10) and the pair lies together in C(60+o, o)."""
    return sum(
        Fraction(
            comb(TICKET, o) * comb(UNIVERSE - TICKET, TICKET - o),
            comb(UNIVERSE, TICKET),
        )
        * comb(UNIVERSE - 2 * TICKET + o, o)
        for o in range(TICKET + 1)
    )


def p_within(p: Fraction | float, draws: int) -> float:
    return 1.0 - (1.0 - float(p)) ** draws


def best_ticket_pmf() -> dict[int, Fraction]:
    """Exact law of the best of the eight tickets of one layer.

    Hits over the eight blocks of a partition are multivariate hypergeometric;
    P(max <= m) is the x^20 coefficient of (sum_{h<=m} C(10,h) x^h)^8 / C(80,20).
    """
    cdf: dict[int, Fraction] = {}
    for m in range(TICKET + 1):
        poly = [1] + [0] * DRAWN
        for _ in range(PER_LAYER):
            nxt = [0] * (DRAWN + 1)
            for used, weight in enumerate(poly):
                if not weight:
                    continue
                for h in range(min(m, DRAWN - used) + 1):
                    nxt[used + h] += weight * comb(TICKET, h)
            poly = nxt
        cdf[m] = Fraction(poly[DRAWN], TOTAL_DRAWS)
    return {m: cdf[m] - (cdf[m - 1] if m else 0) for m in range(TICKET + 1)}


def nominal_return_rates() -> tuple[float, float]:
    """(with the 10/10 prize, without it) expected payout per yuan staked."""
    pmf = ticket_pmf()
    total = sum(float(pmf[h]) * prize for h, prize in PRIZES.items())
    jackpot = float(pmf[10]) * PRIZES[10]
    return total / TICKET_PRICE, (total - jackpot) / TICKET_PRICE


def null_best_ticket(
    layers: list[list[list[int]]], n_layers: int, n_sim: int = 200_000, seed: int = 155
) -> dict:
    """Best ticket among the first ``n_layers`` on uniform draws (simulation;
    layers overlap, so there is no closed form beyond one layer)."""
    tickets = [t for layer in layers[:n_layers] for t in layer]
    return null_best_of(tickets, n_sim=n_sim, seed=seed)


def null_best_of(
    tickets: list[list[int]], n_sim: int = 200_000, seed: int = 155
) -> dict:
    """Best of ``tickets`` on uniform draws, by simulation."""
    member = np.zeros((len(tickets), UNIVERSE), dtype=np.int16)
    for i, t in enumerate(tickets):
        member[i, np.asarray(t) - 1] = 1
    rng = np.random.default_rng(seed)
    best = np.empty(n_sim, dtype=np.int16)
    step = 50_000
    for start in range(0, n_sim, step):
        size = min(step, n_sim - start)
        order = rng.random((size, UNIVERSE)).argsort(axis=1)[:, :DRAWN]
        drawn = np.zeros((size, UNIVERSE), dtype=np.int16)
        np.put_along_axis(drawn, order, 1, axis=1)
        best[start : start + size] = (drawn @ member.T).max(axis=1)
    counts = np.bincount(best, minlength=TICKET + 1)
    return {"mean": float(best.mean()), "pmf": (counts / n_sim).tolist()}


# ───────────────────────────── scoring ─────────────────────────────


def score_draw(
    layers: list[list[list[int]]], drawn: set[int] | frozenset[int]
) -> list[list[int]]:
    """Hits of every ticket, layer by layer."""
    return [[len(drawn.intersection(t)) for t in layer] for layer in layers]


def load_draws(
    data_path: Path,
    first_issue: int,
    before_date: str,
    last_issue: int | None = None,
) -> list[Draw]:
    """Draws from ``first_issue`` (to ``last_issue`` if given) that happened
    strictly before ``before_date``: the page for a date is written before
    that day's draw."""
    seen: dict[int, Draw] = {}
    with open(data_path, newline="") as fh:
        for row in csv.DictReader(fh):
            issue = int(row["issue"])
            if issue < first_issue or row["date"] >= before_date:
                continue
            if last_issue is not None and issue > last_issue:
                continue
            nums = frozenset(int(row[f"num_{i}"]) for i in range(1, DRAWN + 1))
            if len(nums) != DRAWN:
                raise ValueError(f"issue {issue}: expected {DRAWN} distinct numbers")
            seen[issue] = Draw(issue, row["date"], nums)
    return [seen[k] for k in sorted(seen)]


def summarize(net: dict, draws: list[Draw], draws_after_window: int = 0) -> dict:
    """Score ``draws`` (the frozen target window). ``draws_after_window`` only
    records how many later draws exist; they are not scored."""
    layers = net["layers"]
    per_draw = []
    for d in draws:
        hits = score_draw(layers, d.numbers)
        per_draw.append(
            {
                "issue": d.issue,
                "date": d.date,
                "hits": hits,
                "best_by_layer": [max(layer) for layer in hits],
            }
        )
    by_layers = []
    for k in PLAYED:
        flat = [h for d in per_draw for layer in d["hits"][:k] for h in layer]
        hist = [flat.count(h) for h in range(TICKET + 1)]
        tickets = PER_LAYER * k * len(draws)
        best = [max(d["best_by_layer"][:k]) for d in per_draw]
        by_layers.append(
            {
                "layers": k,
                "tickets": tickets,
                "cost": tickets * TICKET_PRICE,
                "histogram": hist,
                "at_least_7": sum(hist[7:]),
                "expected_at_least_7": tickets * float(tail(7)),
                "jackpots": hist[10],
                "prize": sum(hist[h] * prize for h, prize in PRIZES.items()),
                "best_mean": float(np.mean(best)) if best else None,
            }
        )
    return {
        "sha256": net["sha256"],
        "target_issues": net["target_issues"],
        "draws": len(draws),
        "draws_after_window": draws_after_window,
        "per_draw": per_draw,
        "by_layers": by_layers,
    }


def summarize_ten(ten: dict, draws: list[Draw]) -> dict:
    """Score the ten E156 tickets (A1..B5) on ``draws``."""
    names = list(ten["tickets"])
    per_draw = []
    for d in draws:
        hits = {
            name: len(d.numbers.intersection(ten["tickets"][name])) for name in names
        }
        per_draw.append(
            {"issue": d.issue, "date": d.date, "hits": hits, "best": max(hits.values())}
        )
    flat = [h for d in per_draw for h in d["hits"].values()]
    hist = [flat.count(h) for h in range(TICKET + 1)]
    tickets = len(names) * len(draws)
    return {
        "sha256": ten["sha256"],
        "target_issues": ten["target_issues"],
        "tickets": len(names),
        "draws": len(draws),
        "per_draw": per_draw,
        "histogram": hist,
        "at_least_7": sum(hist[7:]),
        "expected_at_least_7": tickets * float(tail(7)),
        "jackpots": hist[10],
        "cost": tickets * TICKET_PRICE,
        "prize": sum(hist[h] * prize for h, prize in PRIZES.items()),
        "best_mean": float(np.mean([d["best"] for d in per_draw]))
        if per_draw
        else None,
    }


# ───────────────────────────── report ─────────────────────────────


def _odds(p: float) -> str:
    return f"1/{round(1 / p):,}"


def _fmt_ticket(t: list[int]) -> str:
    return " ".join(f"{v:02d}" for v in t)


def _ten_section(net: dict, ten: dict, ts: dict) -> list[str]:
    """The E156 section: ten frozen tickets, six optional more, exact odds."""
    base = list(ten["tickets"].values())
    extra = list(ten["extension"].values())
    first, last = ten["target_issues"]
    p10 = p_any(base)
    bound = Fraction(len(base) * PER_TICKET, TOTAL_DRAWS)
    wasted = len(base) * PER_TICKET - covered_draws(base)
    layered = net["layers"][0] + net["layers"][1][:2]
    wasted_layered = len(layered) * PER_TICKET - covered_draws(layered)
    wasted_random = float(comb(len(base), 2) * random_pair_waste())
    system_hit = comb(11, 10) * comb(UNIVERSE - 11, DRAWN - 10) + comb(
        UNIVERSE - 11, DRAWN - 11
    )
    lines = [
        "## 6. 只打 10 注: 最优 10 注 (E156)",
        "",
        "10 注用掉全部 80 个号: 20 个号各出现在两注上, 60 个号只出现一次; 任意两注至多共用 1 个号 "
        "(A1–A5 互不重号, B1–B5 互不重号, A_i 与 B_j 在 i≠j 时恰好共用 1 个号)。"
        f"这是 10 注能做到的最少浪费: 被重号浪费的开奖组合只有 {wasted:,} 种 "
        f"(占 {float(1 - p10 / bound):.1e}), 每期至少一注 10/10 = **{_odds(float(p10))}**, "
        f"30 期内至少一次 **{_odds(p_within(p10, 30))}** "
        f"({len(base) * TICKET_PRICE * 30} 元)。冻结哈希 `{ten['sha256'][:8]}…{ten['sha256'][-4:]}`, "
        f"目标期 {first}–{last}, 排布同样不读开奖数据。",
        "",
        "“最优”说的是结构, 不是号码: 10 注随机票平均浪费约 "
        f"{wasted_random:,.0f} 种, 概率只在第 7 位有效数字上低一点; “第 1 层再加 2 注”浪费 "
        f"{wasted_layered:,} 种, 同样可以忽略 (最优 10 注不是在 8 注划分上加注得到的)。"
        "实打实的是 10 注比 8 注多出的 25%。对照: 11 码复式 (11 注 22 元) 只有 "
        f"{_odds(system_hit / TOTAL_DRAWS)}, 不如这 10 注。",
        "",
        "```",
    ]
    lines += [f"{name}  {_fmt_ticket(t)}" for name, t in ten["tickets"].items()]
    lines += [
        "```",
        "",
        "想加到 11–16 注时依次加 C1…C6 (各取上面每注的一个独占号, 加到几注都仍是该注数下的最优):",
        "",
        "```",
    ]
    lines += [f"{name}  {_fmt_ticket(t)}" for name, t in ten["extension"].items()]
    lines += [
        "```",
        "",
        "| 注数 | 每期至少一注 10/10 | 30 期内至少一次 | 30 期成本 |",
        "|---:|---:|---:|---:|",
    ]
    for q in (0, 2, 4, 6):
        p = float(p_any(base + extra[:q]))
        m = len(base) + q
        lines.append(
            f"| {m} | {_odds(p)} | {_odds(p_within(p, 30))} | {m * TICKET_PRICE * 30} 元 |"
        )
    lines += [
        "",
        f"**结算** ({first}–{last}, 已开 {ts['draws']}/{last - first + 1} 期, 只计 A/B 十注):",
        "",
    ]
    if not ts["draws"]:
        lines += ["尚无已开奖的目标期。", ""]
        return lines
    null_mean = null_best_of(base, n_sim=100_000)["mean"]
    lines += [
        "| 票·期 | ≥7 中 (随机期望) | 10/10 | 每期最佳票均值 (随机期望) | 成本 | 名义奖金 | 回收 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {ts['tickets'] * ts['draws']} | {ts['at_least_7']} ({ts['expected_at_least_7']:.2f}) | "
        f"{ts['jackpots']} | {ts['best_mean']:.2f} ({null_mean:.2f}) | {ts['cost']:,} 元 | "
        f"{ts['prize']:,} 元 | {ts['prize'] / ts['cost']:.0%} |",
        "",
    ]
    return lines


def render(
    target_date: str,
    net: dict,
    summary: dict,
    ten: dict | None = None,
    ten_summary: dict | None = None,
) -> str:
    first, last = net["target_issues"]
    with_jackpot, without_jackpot = nominal_return_rates()
    lines = [
        f"# 🕸️ 选十分层网 (E155) — {target_date}",
        "",
        f"64 注冻结的选十票, 分 8 层, 每层 8 注正好覆盖 01–80; 打前 K 层就是每期 8K 注。"
        f"冻结哈希 `{net['sha256'][:8]}…{net['sha256'][-4:]}`, 目标期 {first}–{last}, "
        "号码排布只由 E152 已公布的哈希决定, 没有用到任何开奖数据。",
        "",
        "**这不是预测。** 任何 10 个号 10/10 的概率都是 1/8,911,711; 任何划分的 8 注概率完全相同。"
        "能提高头奖概率的只有注数, 这张网保证加的每一注几乎不被重号浪费 "
        "(不同层的两注至多重 2 个号, 是两个划分之间能做到的最少)。",
        "",
        "## 1. 打几层: 每期与 30 期的头奖概率 (精确)",
        "",
        "| 层数 | 每期注数 | 每期成本 | 每期至少一注 10/10 | 30 期内至少一次 | 30 期成本 | 平均等待 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in range(1, MAX_LAYERS + 1):
        p = float(p_draw(k))
        n = PER_LAYER * k
        lines.append(
            f"| {k} | {n} | {n * TICKET_PRICE} 元 | {_odds(p)} | {_odds(p_within(p, 30))} | "
            f"{n * TICKET_PRICE * 30:,} 元 | {1 / p / DRAWS_PER_YEAR:,.0f} 年 |"
        )
    bound = Fraction(PER_LAYER * MAX_LAYERS * PER_TICKET, TOTAL_DRAWS)
    loss = float(1 - p_draw(MAX_LAYERS) / bound)
    lines += [
        "",
        f"概率与注数成正比 ({PER_LAYER * MAX_LAYERS} 注时只比上限少 {loss:.6%})。"
        "成本同样成正比: 每花 1 元的头奖概率不变。",
        "",
        "## 2. 同样 480 元, 缩短周期",
        "",
        "| 打法 | 期数 | 至少一次 10/10 |",
        "|---|---:|---:|",
    ]
    for k, draws in ((1, 30), (2, 15), (3, 10), (5, 6), (6, 5)):
        lines.append(
            f"| 前 {k} 层 × 每期 {PER_LAYER * k} 注 | {draws} | "
            f"{_odds(p_within(p_draw(k), draws))} |"
        )
    lines += [
        "",
        "240 注集中在更少的期数里买, 概率不变, 只是更早知道结果。",
        "",
        "## 3. 冻结的 64 注",
        "",
    ]
    for a, layer in enumerate(net["layers"]):
        pairs = sum(net["consecutive_pairs"][a])
        note = "无连号" if pairs == 0 else f"{pairs} 注各含 1 对连号"
        lines += [f"**第 {a + 1} 层** ({note})", "", "```"]
        lines += [f"{i + 1}  {_fmt_ticket(t)}" for i, t in enumerate(layer)]
        lines += ["```", ""]

    lines += [
        "## 4. 均匀开奖下 30 期里会看到什么 (期望张数)",
        "",
        "| 打法 | 票·期 | ≥7 中 (80 元起) | ≥8 中 (720 元起) | ≥9 中 (8,000 元起) | 10/10 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in PLAYED:
        n = PER_LAYER * k * 30
        cells = " | ".join(f"{n * float(tail(h)):.4g}" for h in (7, 8, 9, 10))
        lines.append(f"| 前 {k} 层 | {n:,} | {cells} |")
    lines += [
        "",
        "见到一张 7 中或 8 中的票是这些期望的正常兑现, 不是“网在起作用”的证据。",
        "",
        f"## 5. 目标窗口内的结算 ({first}–{last}, 已开 {summary['draws']}/"
        f"{last - first + 1} 期)",
        "",
    ]
    if summary.get("draws_after_window"):
        lines += [
            f"窗口之后又开了 {summary['draws_after_window']} 期, 不计入本页 "
            "(这张网照打, 每期概率不变; 只是事先登记的结算窗口到此为止)。",
            "",
        ]
    if not summary["draws"]:
        lines += ["尚无已开奖的目标期。", ""]
    else:
        one_layer = float(sum(h * p for h, p in best_ticket_pmf().items()))
        nulls = {
            k: null_best_ticket(net["layers"], k, n_sim=100_000)["mean"] for k in PLAYED
        }
        lines += [
            "| 打法 | 票·期 | ≥7 中 (随机期望) | 10/10 | 每期最佳票均值 (随机期望) | 成本 | 名义奖金 | 回收 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in summary["by_layers"]:
            k = row["layers"]
            expect = one_layer if k == 1 else nulls[k]
            lines.append(
                f"| 前 {k} 层 | {row['tickets']} | {row['at_least_7']} "
                f"({row['expected_at_least_7']:.2f}) | {row['jackpots']} | "
                f"{row['best_mean']:.2f} ({expect:.2f}) | {row['cost']:,} 元 | "
                f"{row['prize']:,} 元 | {row['prize'] / row['cost']:.0%} |"
            )
        lines += [
            "",
            f"最近 {min(RECENT, summary['draws'])} 期各层最佳票 (每层 8 注命中合计恒为 20, "
            "是恒等式不是成绩):",
            "",
            "| 期号 | "
            + " | ".join(f"层{a + 1}" for a in range(MAX_LAYERS))
            + " | 全网最佳 |",
            "|---|" + "---:|" * (MAX_LAYERS + 1),
        ]
        for d in summary["per_draw"][-RECENT:]:
            cells = " | ".join(str(v) for v in d["best_by_layer"])
            lines.append(f"| {d['issue']} | {cells} | {max(d['best_by_layer'])} |")
        lines.append("")

    if ten is not None and ten_summary is not None:
        lines += _ten_section(net, ten, ten_summary)
    lines += [
        f"## {7 if ten is not None and ten_summary is not None else 6}. 读这页时要记住的",
        "",
        "- 任何划分的头奖概率相同, 所以这张网不比别的 8 注“更准”; 它只是把加注做到不浪费。",
        f"- 选十名义返奖率 {with_jackpot:.1%}, 其中一半来自头奖; 不中头奖时长期回收约 "
        f"{without_jackpot:.1%}。无论打几层, 期望都是亏损。",
        f"- 每期 {PER_LAYER} 注时平均约 {1 / float(p_draw(1)) / DRAWS_PER_YEAR:,.0f} 年出一次头奖, "
        f"{PER_LAYER * MAX_LAYERS} 注约 {1 / float(p_draw(MAX_LAYERS)) / DRAWS_PER_YEAR:,.0f} 年; "
        "缩短的是比例, 不是量级。",
        "- 各层每期 8 注命中合计恒为 20, 平均每注 2.5 是恒等式; 看的是最佳票与 ≥7 的次数, "
        "它们与随机期望的差别纯属抽样波动。",
        "- 头奖在奖池不足时会被摊薄 (E139); 票内少连号只影响分奖, 不影响中奖概率。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E155 layered pick-10 net daily page")
    ap.add_argument("--date", required=True, help="report date YYYY-MM-DD")
    ap.add_argument("--data", default=str(DATA_FILE))
    ap.add_argument("--forecast-dir", default=str(FORECAST_DIR))
    args = ap.parse_args(argv)

    net = load_net()
    first, last = net["target_issues"]
    every = load_draws(Path(args.data), first, args.date)
    window = [d for d in every if d.issue <= last]
    summary = summarize(net, window, draws_after_window=len(every) - len(window))
    # The ten are a separate frozen file: if it is missing or altered, still
    # write the layered-net page, say so loudly and exit non-zero.
    ten = ten_summary = None
    status = 0
    try:
        ten = load_ten()
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"[jackpot_net] ERROR: E156 ten tickets unavailable: {exc}\n")
        status = 1
    if ten is not None:
        ten_first, ten_last = ten["target_issues"]
        ten_summary = summarize_ten(
            ten, load_draws(Path(args.data), ten_first, args.date, last_issue=ten_last)
        )
    out_dir = Path(args.forecast_dir) / args.date
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "JACKPOT_NET.md").write_text(
        render(args.date, net, summary, ten, ten_summary)
    )
    (out_dir / "jackpot_net.json").write_text(
        json.dumps({**summary, "ten": ten_summary}, ensure_ascii=False, indent=1)
    )
    sys.stdout.write(
        f"[jackpot_net] {summary['draws']} draws scored -> {out_dir / 'JACKPOT_NET.md'}\n"
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
