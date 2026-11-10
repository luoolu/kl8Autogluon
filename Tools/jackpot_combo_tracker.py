"""Jackpot combo (cell10 ∪ jack10) tracker.

Maintains per-day max hit stats for cell10 / jack10 / combined, enabling the
daily PRECISION_REPORT to show tail history (P(max≥6/7/8)) from 24+ days of
history. Separate from signal_health_monitor since we track max-hit tail, not
per-group hit rate.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
TRACKER_PATH = PRED_BASE / "_jackpot_combo_tracker.json"

N_UNIVERSE = 80
N_DRAWN = 20
TICKET_SIZE = 10  # cell10 / jack10 每组 10 号
GROUPS_PER_STRATEGY = 75  # cell10、jack10 各 75 组, 组合 = 150 组


def random_any_ge(n_tickets: int, k: int, ticket_size: int = TICKET_SIZE) -> float:
    """随机基线 (独立近似): ``n_tickets`` 张随机票里至少一张命中 ≥ ``k`` 的概率.

    单票概率取精确值 p = P(Hypergeom(80, 20, ticket_size) ≥ k); 票与票之间按相互
    独立处理, 即 1 − (1 − p)^n, 所以只是近似 (实际的票彼此重号)。基线必须按
    实际票数算: 150 张票不能和 75 张票的基线比。
    """
    p = sum(
        math.comb(ticket_size, i) * math.comb(N_UNIVERSE - ticket_size, N_DRAWN - i)
        for i in range(k, min(ticket_size, N_DRAWN) + 1)
    ) / math.comb(N_UNIVERSE, N_DRAWN)
    return 1.0 - (1.0 - p) ** n_tickets


def _baseline_line() -> str:
    parts = []
    for label, n_groups in (
        ("单策略", GROUPS_PER_STRATEGY),
        ("组合", 2 * GROUPS_PER_STRATEGY),
    ):
        tails = ", ".join(
            f"P(≥{k})={random_any_ge(n_groups, k):.1%}" for k in (6, 7, 8)
        )
        parts.append(f"{label} {n_groups} 组 {tails}")
    return (
        "> 随机基线 (独立近似 1−(1−p)^n, p 为单组 10 号的超几何精确值): "
        + "; ".join(parts)
        + "."
    )


@dataclass(frozen=True)
class DayTail:
    date: str
    cell10_max: int
    jack10_max: int
    combined_max: int
    actual_known: bool


def _load_actuals() -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    if not DATA_FILE.exists():
        return out
    with DATA_FILE.open() as f:
        for row in csv.DictReader(f):
            d = row.get("date", "").strip()
            if not d:
                continue
            try:
                out[d] = {int(row[f"num_{i}"]) for i in range(1, 21)}
            except (ValueError, KeyError):
                continue
    return out


def _load_groups(path: Path, num_cols: int) -> list[set[int]]:
    groups: list[set[int]] = []
    if not path.exists():
        return groups
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                s = {
                    int(row[f"num_{i}"])
                    for i in range(1, num_cols + 1)
                    if f"num_{i}" in row and row[f"num_{i}"]
                }
                if s:
                    groups.append(s)
            except (ValueError, KeyError):
                continue
    return groups


def compute_day(
    date: str, actuals: dict[str, set[int]] | None = None
) -> DayTail | None:
    """Compute cell10/jack10/combined max for a date. Returns None if neither file exists."""
    if actuals is None:
        actuals = _load_actuals()
    folder = PRED_BASE / date
    c_path = folder / "we_cell_groups_10.csv"
    j_path = folder / "we_jackpot_10.csv"
    cells = _load_groups(c_path, 10)
    jacks = _load_groups(j_path, 10)
    if not cells and not jacks:
        return None
    draw = actuals.get(date)
    if draw is None:
        # Actual unknown yet — compute placeholder maxes as 0 so we can still
        # report pool info. combined_max stays 0.
        return DayTail(
            date=date, cell10_max=0, jack10_max=0, combined_max=0, actual_known=False
        )
    c_max = max((len(g & draw) for g in cells), default=0)
    j_max = max((len(g & draw) for g in jacks), default=0)
    return DayTail(
        date=date,
        cell10_max=c_max,
        jack10_max=j_max,
        combined_max=max(c_max, j_max),
        actual_known=True,
    )


def scan_history(start: str | None = None, end: str | None = None) -> list[DayTail]:
    """Walk all forecast folders and collect DayTail when data is available."""
    actuals = _load_actuals()
    rows: list[DayTail] = []
    for folder in sorted(PRED_BASE.glob("2*-*-*")):
        if not folder.is_dir():
            continue
        d = folder.name
        if start and d < start:
            continue
        if end and d > end:
            continue
        t = compute_day(d, actuals)
        if t is not None and t.actual_known:
            rows.append(t)
    return rows


def summarize(rows: list[DayTail]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n_days": 0}

    def tail_pct(vals: list[int], k: int) -> float:
        return 100 * sum(1 for v in vals if v >= k) / n

    c_vals = [r.cell10_max for r in rows]
    j_vals = [r.jack10_max for r in rows]
    cb_vals = [r.combined_max for r in rows]

    return {
        "n_days": n,
        "range": f"{rows[0].date} ~ {rows[-1].date}",
        "cell10": {
            "mean": sum(c_vals) / n,
            "max": max(c_vals),
            "pct_ge6": tail_pct(c_vals, 6),
            "pct_ge7": tail_pct(c_vals, 7),
            "pct_ge8": tail_pct(c_vals, 8),
        },
        "jack10": {
            "mean": sum(j_vals) / n,
            "max": max(j_vals),
            "pct_ge6": tail_pct(j_vals, 6),
            "pct_ge7": tail_pct(j_vals, 7),
            "pct_ge8": tail_pct(j_vals, 8),
        },
        "combined": {
            "mean": sum(cb_vals) / n,
            "max": max(cb_vals),
            "pct_ge6": tail_pct(cb_vals, 6),
            "pct_ge7": tail_pct(cb_vals, 7),
            "pct_ge8": tail_pct(cb_vals, 8),
        },
    }


def update_tracker(today: str) -> dict:
    """Load cached tracker, extend with any new dates strictly before `today`,
    persist, and return summary + daily rows.
    """
    existing: dict = {}
    if TRACKER_PATH.exists():
        with TRACKER_PATH.open() as f:
            existing = json.load(f)
    days = existing.get("days", {})
    actuals = _load_actuals()

    new_count = 0
    for folder in sorted(PRED_BASE.glob("2*-*-*")):
        if not folder.is_dir():
            continue
        d = folder.name
        if d >= today:
            continue
        if d in days and days[d].get("actual_known"):
            continue
        t = compute_day(d, actuals)
        if t is None:
            continue
        days[d] = {
            "cell10_max": t.cell10_max,
            "jack10_max": t.jack10_max,
            "combined_max": t.combined_max,
            "actual_known": t.actual_known,
        }
        new_count += 1

    rows = [
        DayTail(
            date=d,
            cell10_max=v["cell10_max"],
            jack10_max=v["jack10_max"],
            combined_max=v["combined_max"],
            actual_known=v.get("actual_known", True),
        )
        for d, v in sorted(days.items())
        if v.get("actual_known")
    ]

    summary = summarize(rows)
    out = {
        "updated_at": today,
        "new_dates_added": new_count,
        "days": days,
        "summary": summary,
    }
    with TRACKER_PATH.open("w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


def today_pool_info(date: str) -> dict:
    """Compute today's cell10 + jack10 pool info (union, overlap, coverage).
    Used to show the 150-group portfolio for a date without known actual.
    """
    folder = PRED_BASE / date
    cells = _load_groups(folder / "we_cell_groups_10.csv", 10)
    jacks = _load_groups(folder / "we_jackpot_10.csv", 10)
    info: dict = {
        "cell10_n_groups": len(cells),
        "jack10_n_groups": len(jacks),
        "combined_n_groups": len(cells) + len(jacks),
    }
    if cells:
        cell_union = set().union(*cells)
        info["cell10_union_size"] = len(cell_union)
        info["cell10_union"] = sorted(cell_union)
    if jacks:
        jack_union = set().union(*jacks)
        info["jack10_union_size"] = len(jack_union)
        info["jack10_union"] = sorted(jack_union)
    if cells and jacks:
        cell_union = set().union(*cells)
        jack_union = set().union(*jacks)
        combo = cell_union | jack_union
        info["combined_union_size"] = len(combo)
        info["combined_union"] = sorted(combo)
        info["overlap_nums"] = sorted(cell_union & jack_union)
    return info


def render_markdown(today: str) -> str:
    """Render markdown block for Section 11: combo pool + historical tail."""
    tracker = update_tracker(today)
    summary = tracker.get("summary", {})
    pool = today_pool_info(today)

    lines: list[str] = []
    lines.append("### Jackpot 组合池 (cell10 ∪ jack10, 150 组 × 10 号) [E53]")
    lines.append("")
    lines.append(
        "**设计**: cell10 (E43 cell-pattern) + jack10 (E45 set-cover) 两种策略独立, 相关系数 +0.40 (与 LSTM 接近独立, −0.06/+0.23)."
    )
    lines.append("")

    if summary.get("n_days", 0) > 0:
        n = summary["n_days"]
        rng = summary["range"]
        c = summary["cell10"]
        j = summary["jack10"]
        cb = summary["combined"]
        lines.append(f"#### 历史 tail (N={n} 天, {rng})")
        lines.append("")
        lines.append("| 策略 | mean max | max | P(≥6) | P(≥7) | P(≥8) |")
        lines.append("|------|----------|-----|-------|-------|-------|")
        lines.append(
            f"| cell10 (E43)   | {c['mean']:.2f} | {c['max']} | {c['pct_ge6']:.1f}% | **{c['pct_ge7']:.1f}%** | {c['pct_ge8']:.1f}% |"
        )
        lines.append(
            f"| jack10 (E45)   | {j['mean']:.2f} | {j['max']} | {j['pct_ge6']:.1f}% | {j['pct_ge7']:.1f}% | {j['pct_ge8']:.1f}% |"
        )
        lines.append(
            f"| **组合 (150 组)** | **{cb['mean']:.2f}** | **{cb['max']}** | **{cb['pct_ge6']:.1f}%** | **{cb['pct_ge7']:.1f}%** | **{cb['pct_ge8']:.1f}%** |"
        )
        lines.append("")
        lines.append(_baseline_line())
        lines.append(
            "> ⚠ **月度漂移**: 2026-03 P(≥8)=0%, 2026-04 P(≥8)=11.8% — 非平稳, 需 90+ 天验证."
        )
        lines.append("")

    if pool.get("combined_n_groups", 0) > 0:
        lines.append(f"#### 今日 ({today}) 池")
        lines.append("")
        lines.append(
            f"- cell10: **{pool['cell10_n_groups']} 组**, 并集 {pool.get('cell10_union_size', 0)} 号"
        )
        lines.append(
            f"- jack10: **{pool['jack10_n_groups']} 组**, 并集 {pool.get('jack10_union_size', 0)} 号"
        )
        if "combined_union_size" in pool:
            lines.append(
                f"- **组合并集**: **{pool['combined_union_size']} 号** / 80 (覆盖 {pool['combined_union_size'] / 80 * 100:.0f}%)"
            )
            lines.append(
                f"- **重叠号**: {len(pool.get('overlap_nums', []))} 个: "
                f"{', '.join(f'{n:02d}' for n in pool.get('overlap_nums', []))}"
            )
        lines.append("")
        if "combined_union" in pool:
            lines.append(
                f"**组合并集池** ({pool['combined_union_size']} 号): "
                f"{', '.join(f'{n:02d}' for n in pool['combined_union'])}"
            )
            lines.append("")

    lines.append(
        "> **用法**: 150 组全下 = ¥750/天 (¥5/组). "
        "与 LSTM 独立 (r=−0.06/+0.23), 可作单注 LSTM/WE10 补充. 不追求 EV (KL8 57.5% 返奖率天花板)."
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True, help="YYYY-MM-DD of target date")
    parser.add_argument(
        "--markdown", action="store_true", help="Emit markdown block to stdout"
    )
    args = parser.parse_args()
    if args.markdown:
        print(render_markdown(args.date))
    else:
        out = update_tracker(args.date)
        print(json.dumps(out.get("summary", {}), indent=2, ensure_ascii=False))
