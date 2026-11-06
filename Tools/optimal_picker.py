"""Optimal-picker determination — the single authoritative "best number picker".

Continuously (each daily run) reads the pipeline's CI-ranked leaderboard
(`method_stats.json::top_methods` ∪ `::reliable_methods`) and crowns THE optimal
picker per objective, with brutally honest proven/unproven labels grounded in
sample size + CI. The two source lists must be merged: `top_methods` is the
display top-50 (short-history density family, n≈12), while the only long-horizon
*proven* picker (AG_Chronos2, n≈139, CI_lo>0.25) lives in `reliable_methods` —
reading `top_methods` alone would silently drop the sole real edge.

* **Hit-rate (proven):** the method with the largest sample (n≥30) whose
  bootstrap 95%CI lower bound clears 0.25 — i.e. *statistically proven* above
  random. As of 2026-05-30 only the AG_Chronos2 cluster qualifies (~0.265).
* **Best-available short-horizon (unproven):** highest CI-lower-bound among the
  short-history (n≈10) reliable pools — the LSTM density family (~0.30 point,
  CI includes random) — explicitly flagged NOT statistically proven.
* **More-hits (multi-ticket):** the de-correlated max-of-k construction carried
  in `method_stats.json::multi_ticket` — a mechanical max-over-k lever, not a
  per-ticket edge.

E89/E100/E101/E102 all confirm KL8 is i.i.d. Bernoulli(0.25): no picker reaches
the 10-12/20 goal, and only AG_Chronos2 beats random on a fair sample. This tool
makes that determination explicit and self-updating, rather than letting inflated
small-n tables imply false confidence.
"""

from __future__ import annotations

RANDOM_BAR = 0.25
AG_CEILING = 0.265
LONG_MIN_N = 30  # "fair sample" threshold for a proven claim


def _alive(m: dict) -> bool:
    return not m.get("dead", False)


def _merge_methods(*lists: list[dict]) -> list[dict]:
    """Union method dicts across sources, dedup by ``method`` name (first wins).

    ``top_methods`` and ``reliable_methods`` overlap on a few short-horizon pools
    with identical stats, so first-wins is lossless; the long-horizon AG cluster
    lives only in ``reliable_methods`` and is appended on its first sighting.
    """
    seen: set[str] = set()
    merged: list[dict] = []
    for lst in lists:
        for m in lst or []:
            name = m.get("method", "")
            if name and name in seen:
                continue
            if name:
                seen.add(name)
            merged.append(m)
    return merged


FDR_MAX = 0.05


def _passes_fdr(m: dict, bar: float = RANDOM_BAR) -> bool:
    """CI_lo above the bar *and* a BH q below FDR_MAX; a missing q never passes."""
    return m.get("ci_lo", 0.0) > bar and m.get("fdr_q", 1.0) < FDR_MAX


def proven_optimal(
    top_methods: list[dict], min_n: int = LONG_MIN_N, bar: float = RANDOM_BAR
) -> dict | None:
    """Best long-horizon (n≥min_n) picker by CI lower bound; ``proven`` iff CI_lo>bar."""
    cands = [m for m in top_methods if m.get("n_days", 0) >= min_n and _alive(m)]
    if not cands:
        return None
    best = max(cands, key=lambda m: m.get("ci_lo", 0.0))
    # E152: an unadjusted CI_lo over 491 methods clears the bar by chance alone.
    passed = _passes_fdr(best, bar)
    return {**best, "proven": passed}


def best_available_short(
    top_methods: list[dict], min_n: int = 5, max_n: int = LONG_MIN_N - 1
) -> dict | None:
    """Best short-horizon (min_n≤n≤max_n) reliable pool by CI lower bound (tiebreak hit_rate).

    Always 'unproven' by construction (small sample); caller must label it so.
    """
    cands = [
        m for m in top_methods if min_n <= m.get("n_days", 0) <= max_n and _alive(m)
    ]
    if not cands:
        return None
    return max(cands, key=lambda m: (m.get("ci_lo", 0.0), m.get("hit_rate", 0.0)))


def determine(method_stats: dict) -> dict:
    """Produce the full optimal-picker determination from a method_stats dict.

    Merges ``top_methods`` (display top-50, short-horizon) with
    ``reliable_methods`` (where the long-horizon proven AG cluster lives) so the
    sole CI-clear edge is never dropped.
    """
    top = method_stats.get("top_methods", [])
    reliable = method_stats.get("reliable_methods", [])
    pool = _merge_methods(top, reliable)
    return {
        "date": method_stats.get("date", ""),
        "eval_days": method_stats.get("eval_days", 0),
        "n_methods": method_stats.get("total_methods", len(pool)),
        "hit_rate_optimal": proven_optimal(pool),
        "short_horizon_best": best_available_short(pool),
        "multi_ticket": method_stats.get("multi_ticket"),
        "n_proven": sum(
            1
            for m in pool
            if m.get("n_days", 0) >= LONG_MIN_N
            and _alive(m)
            and _passes_fdr(m)
        ),
    }


def _fmt_method(m: dict | None) -> str:
    if not m:
        return "—"
    return (
        f"`{m.get('method', '?')}` — 命中率 {m.get('hit_rate', 0):.1%}, "
        f"95%CI [{m.get('ci_lo', 0):.1%}, {m.get('ci_hi', 0):.1%}], n={m.get('n_days', 0)}"
    )


_BEGIN = "<!-- OPTIMAL-PICKER-BEGIN -->"
_END = "<!-- OPTIMAL-PICKER-END -->"


def build_optimal_md(det: dict) -> str:
    """Render the authoritative OPTIMAL_PICKER.md content."""
    hr = det.get("hit_rate_optimal")
    short = det.get("short_horizon_best")
    proven = bool(hr and hr.get("proven"))
    lines = [
        _BEGIN,
        f"# 🏆 最优选号器结论 — {det.get('date', '')}",
        "",
        f"> 评估 {det.get('eval_days', 0)} 天 / {det.get('n_methods', 0)} 方法。"
        f"诚实判定: KL8 ≈ i.i.d. Bernoulli(0.25); 公平样本(n≥{LONG_MIN_N})下 "
        f"**{det.get('n_proven', 0)} 个方法通过全方法 FDR 校正**。",
        "",
        "## ① 命中率最优 (通过多重校正, 仍需前向复现)"
        if proven
        else "## ① 命中率最优 (未通过多重校正, 与随机无差别)",
        "",
        f"- {_fmt_method(hr)}",
        (
            "- **判定**: CI 下界 > 0.25 且 FDR q<0.05 → 回看样本内通过多重校正; 这不是前向证据, 下注前应先冻结复现。"
            if proven
            else "- **判定**: 未通过全方法 FDR 校正 → 这是从几百个方法中挑出的最大值, 不能说优于随机。"
        ),
        "",
        "## ② 短历史最佳可得 (点估计高, 未证实)",
        "",
        f"- {_fmt_method(short)}",
        "- **判定**: 短样本且未校正 → 只是当前点估计最高, 不是优势。",
        "",
    ]
    mt = det.get("multi_ticket")
    if isinstance(mt, dict):
        tickets = mt.get("tickets") or []
        labels = mt.get("labels") or [
            t.get("method", "?") for t in tickets if isinstance(t, dict)
        ]
        union = mt.get("union") or mt.get("union_pool") or []
        union_size = mt.get("union_size") or len(union)
        backtest = mt.get("backtest", "")
        lines += [
            "## ③ “更多命中”最优 (去相关多注 max-of-k — 机械杠杆)",
            "",
            f"- 构造 (k={len(labels)} 注): {' + '.join(str(x) for x in labels)}"
            if labels
            else "- (见 method_stats.json multi_ticket)",
        ]
        if backtest:
            lines.append(f"- 回测: {backtest}")
        if union:
            lines.append(f"- 并集池 ({union_size} 号): {union}")
        lines += [
            "- **判定**: max-over-k 机械效应, **非 per-ticket edge**; 抬高单注最佳命中数的唯一有据手段。",
            "",
        ]
    lines += [
        "## 说明",
        "- 该结论每日随 `method_stats.json` 自动更新 (按 CI 下界排名, 剔除 dead 方法)。",
        "- 报告中任何 n=5 的 “P(≥8)=80%” 类数字是小样本噪声; 以本结论的 CI 判定为准。",
        "- KL8 长期返奖率 ≈57.5%; 任何构造净负 EV — 娱乐级方差塑形, 非投资。",
        _END,
        "",
    ]
    return "\n".join(lines)


def banner(det: dict) -> str:
    """One-paragraph determination to prepend atop the main report."""
    hr = det.get("hit_rate_optimal") or {}
    short = det.get("short_horizon_best") or {}
    proven = bool(hr.get("proven"))
    tag = "通过多重校正" if proven else "未通过多重校正"
    return (
        f"{_BEGIN}\n"
        f"> 🏆 **最优选号器 ({det.get('date', '')})** — 命中率最优({tag}): "
        f"`{hr.get('method', '—')}` {hr.get('hit_rate', 0):.1%} "
        f"CI[{hr.get('ci_lo', 0):.1%},{hr.get('ci_hi', 0):.1%}] n={hr.get('n_days', 0)}; "
        f"短历史最佳可得(未证实): `{short.get('method', '—')}` {short.get('hit_rate', 0):.1%} n={short.get('n_days', 0)}. "
        f"详见 OPTIMAL_PICKER.md。\n{_END}"
    )


def prepend_block(
    existing: str, block: str, begin: str = _BEGIN, end: str = _END
) -> str:
    """Idempotently prepend ``block``, replacing any prior block with same markers."""
    if begin in existing and end in existing:
        pre = existing.split(begin, 1)[0]
        post = existing.split(end, 1)[1]
        existing = pre + post
    return block.rstrip() + "\n\n" + existing.lstrip("\n")


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import os

    ap = argparse.ArgumentParser(description="Optimal-picker determination")
    ap.add_argument("--date", required=True)
    ap.add_argument("--pred-base", default="Forecasted/kl8")
    args = ap.parse_args(argv)

    date_dir = os.path.join(args.pred_base, args.date)
    ms_path = os.path.join(date_dir, "method_stats.json")
    if not os.path.exists(ms_path):
        print(f"no method_stats.json at {ms_path}; skipping")
        return 0
    det = determine(json.load(open(ms_path)))

    out = os.path.join(date_dir, "OPTIMAL_PICKER.md")
    with open(out, "w") as f:
        f.write(build_optimal_md(det))
    print(f"wrote {out}")

    bn = banner(det)
    for report in ("PRECISION_REPORT.md", "DAILY_SOTA.md"):
        rp = os.path.join(date_dir, report)
        if os.path.exists(rp):
            # E152: read before opening for write; "w" truncates first, which
            # erased these reports down to this banner every day since 2026-06-01.
            with open(rp) as fh:
                existing = fh.read()
            with open(rp, "w") as fh:
                fh.write(prepend_block(existing, bn))
            print(f"prepended optimal-picker banner to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
