"""Compare LSTM/xLSTM **baseline vs covariate** predictions on past dates.

Inputs (per date dir):
  lstm_predictions.csv           ← baseline
  lstm_predictions_cov.csv       ← Phase-2 covariate run
  xlstm_predictions.csv          ← baseline
  xlstm_predictions_cov.csv      ← Phase-2 covariate run

Output:
  experiments/e98_results/COV_VS_BASELINE.md (per-config and per-day diff)

Metrics surfaced
----------------
1. **Per-config jaccard** baseline pool vs cov pool — how much covariates
   actually moved each config.
2. **Per-config hit count** when the actual draw is known — does cov hit
   more numbers than baseline?
3. **Per-day mean / max hit** at the family level — does the cov variant
   raise the family-best hit by a meaningful margin?
4. **Consensus pool** (numbers voted by ≥k configs in each variant) and
   how many of those hit the actual draw.

The script is read-only: it only walks ``Forecasted/kl8/`` and writes a
single report.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "e98_results" / "COV_VS_BASELINE.md"


def load_draws() -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    if not DATA_FILE.exists():
        return out
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = (row.get("date") or "").strip()
            if not d:
                continue
            try:
                nums = {int(row[f"num_{i}"]) for i in range(1, 21)}
            except (KeyError, ValueError):
                continue
            if len(nums) == 20:
                out[d] = nums
    return out


def load_predictions(csv_path: Path, strip_suffix: str = "") -> dict[str, set[int]]:
    """Return {config_label: {pool_numbers}}. Strips ``strip_suffix`` from
    each label so cov labels (``h64_w10_cov`` / ``h64_w10cov``) can be
    matched against the baseline ``h64_w10``."""
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    label_col = "window" if "window" in df.columns else df.columns[0]
    num_cols = [c for c in df.columns if c.startswith("num_")]
    out: dict[str, set[int]] = {}
    for _, row in df.iterrows():
        label = str(row[label_col])
        if strip_suffix:
            # Both '_cov' and 'cov' (xLSTM mode) variants
            if label.endswith(f"_{strip_suffix}"):
                label = label[: -(len(strip_suffix) + 1)]
            elif label.endswith(strip_suffix):
                label = label[: -len(strip_suffix)]
        pool = {int(row[c]) for c in num_cols if pd.notna(row[c])}
        if pool:
            out[label] = pool
    return out


@dataclass
class ConfigComparison:
    config: str
    base_size: int
    cov_size: int
    jaccard: float
    base_hits: int | None
    cov_hits: int | None


def compare_family(
    base: dict[str, set[int]], cov: dict[str, set[int]], draw: set[int] | None
) -> list[ConfigComparison]:
    rows: list[ConfigComparison] = []
    for cfg in sorted(set(base) & set(cov)):
        b, c = base[cfg], cov[cfg]
        union = b | c
        jacc = len(b & c) / len(union) if union else 0.0
        rows.append(
            ConfigComparison(
                config=cfg,
                base_size=len(b),
                cov_size=len(c),
                jaccard=jacc,
                base_hits=(len(b & draw) if draw else None),
                cov_hits=(len(c & draw) if draw else None),
            )
        )
    return rows


def family_summary(rows: list[ConfigComparison]) -> dict:
    if not rows:
        return {}
    jacc = np.array([r.jaccard for r in rows], dtype=float)
    summary: dict = {
        "n_configs": len(rows),
        "jaccard_mean": float(jacc.mean()),
        "jaccard_min": float(jacc.min()),
        "jaccard_max": float(jacc.max()),
    }
    hits_b = [r.base_hits for r in rows if r.base_hits is not None]
    hits_c = [r.cov_hits for r in rows if r.cov_hits is not None]
    if hits_b and hits_c:
        summary.update(
            {
                "base_hits_mean": float(np.mean(hits_b)),
                "base_hits_max": int(max(hits_b)),
                "cov_hits_mean": float(np.mean(hits_c)),
                "cov_hits_max": int(max(hits_c)),
                "cov_lift_mean": float(np.mean(hits_c) - np.mean(hits_b)),
                "cov_lift_max": int(max(hits_c) - max(hits_b)),
                "cov_wins": int(sum(1 for r in rows if r.cov_hits > r.base_hits)),
                "base_wins": int(sum(1 for r in rows if r.cov_hits < r.base_hits)),
                "ties": int(sum(1 for r in rows if r.cov_hits == r.base_hits)),
            }
        )
    return summary


def vote_pool(family: dict[str, set[int]], min_votes: int) -> set[int]:
    """Numbers that appear in at least ``min_votes`` configs."""
    counter: Counter[int] = Counter()
    for pool in family.values():
        for n in pool:
            counter[n] += 1
    return {n for n, c in counter.items() if c >= min_votes}


def render_md(
    dates: list[str],
    summaries: dict[str, dict[str, dict]],
    vote_compare: dict[str, dict[str, dict]],
) -> str:
    lines: list[str] = []
    lines.append("# E98 — LSTM/xLSTM covariate vs baseline comparison")
    lines.append("")
    lines.append(
        "Compares Phase-2 ``--with-covariates`` predictions against the baseline "
        "(no covariates) on dates where the actual draw is known. Both runs use "
        "the same code path and seed schedule; the only difference is whether "
        "five per-draw covariates (dow_sin/cos, tail_imb, zone_imb, repeat_prev) "
        "are concatenated to the LSTM/xLSTM input."
    )
    lines.append("")

    # Per-family summary across all dates
    for family_name in ("lstm", "xlstm"):
        lines.append(f"## {family_name.upper()} — per-day summary")
        lines.append("")
        lines.append(
            "| date | n_cfg | jacc_mean | base_max | cov_max | Δmax | base_mean | cov_mean | Δmean | cov_wins | base_wins | ties |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        agg_jacc: list[float] = []
        agg_lift_mean: list[float] = []
        agg_lift_max: list[int] = []
        agg_wins = 0
        agg_losses = 0
        for d in dates:
            s = summaries.get(d, {}).get(family_name) or {}
            if not s:
                continue
            agg_jacc.append(s.get("jaccard_mean", 0.0))
            if "cov_lift_mean" in s:
                agg_lift_mean.append(s["cov_lift_mean"])
                agg_lift_max.append(s["cov_lift_max"])
                agg_wins += s.get("cov_wins", 0)
                agg_losses += s.get("base_wins", 0)
            lines.append(
                f"| {d} | {s.get('n_configs', 0)} | {s.get('jaccard_mean', 0):.3f} | "
                f"{s.get('base_hits_max', 0)} | {s.get('cov_hits_max', 0)} | "
                f"{s.get('cov_lift_max', 0):+d} | "
                f"{s.get('base_hits_mean', 0):.2f} | {s.get('cov_hits_mean', 0):.2f} | "
                f"{s.get('cov_lift_mean', 0):+.2f} | "
                f"{s.get('cov_wins', 0)} | {s.get('base_wins', 0)} | {s.get('ties', 0)} |"
            )
        lines.append("")
        if agg_jacc:
            lines.append(
                f"**{family_name.upper()} aggregate**: avg jaccard "
                f"= {np.mean(agg_jacc):.3f}; "
                f"cov-mean lift avg = {np.mean(agg_lift_mean) if agg_lift_mean else 0:.2f} hits; "
                f"cov-max lift avg = {np.mean(agg_lift_max) if agg_lift_max else 0:.2f} hits; "
                f"per-config wins cov vs base = **{agg_wins} vs {agg_losses}**."
            )
            lines.append("")

    # Vote-pool consensus comparison
    lines.append("## Consensus vote-pool comparison")
    lines.append("")
    lines.append(
        "Voted at ≥75% configs. Asks whether cov *family-level consensus* "
        "(the pool the downstream SOTA selector reads) hits more numbers."
    )
    lines.append("")
    lines.append("| date | family | base size/hit | cov size/hit | Δhits |")
    lines.append("|---|---|---:|---:|---:|")
    for d in dates:
        for fam in ("lstm", "xlstm"):
            v = vote_compare.get(d, {}).get(fam) or {}
            if not v:
                continue
            lines.append(
                f"| {d} | {fam} | {v['base_size']}/{v['base_hits']} | "
                f"{v['cov_size']}/{v['cov_hits']} | {v['delta']:+d} |"
            )
    lines.append("")

    # Bottom-line summary
    lines.append("## Bottom line")
    lines.append("")
    # Compute family-wide cov-wins
    cov_wins = 0
    base_wins = 0
    for d in dates:
        for fam in ("lstm", "xlstm"):
            v = vote_compare.get(d, {}).get(fam) or {}
            if not v:
                continue
            if v["cov_hits"] > v["base_hits"]:
                cov_wins += 1
            elif v["cov_hits"] < v["base_hits"]:
                base_wins += 1
    lines.append(
        f"At the **family-consensus level**: cov wins {cov_wins}, baseline wins "
        f"{base_wins}, ties {2 * len(dates) - cov_wins - base_wins}."
    )
    lines.append("")
    lines.append(
        "Promotion rule (proposed): promote covariate predictions to the "
        "default pipeline only if **cov_wins ≥ 1.5 × base_wins** across at "
        "least 5 days. Otherwise keep cov as a parallel signal source in "
        "E97 hyper-consensus / multi-ticket."
    )
    return "\n".join(lines) + "\n"


def run(dates: list[str], out_path: Path) -> int:
    draws = load_draws()
    summaries: dict[str, dict[str, dict]] = {}
    vote_compare: dict[str, dict[str, dict]] = {}
    for d in dates:
        date_dir = PRED_BASE / d
        if not date_dir.exists():
            print(f"[cov_vs_baseline] skip {d}: no dir")
            continue
        draw = draws.get(d)

        lstm_base = load_predictions(date_dir / "lstm_predictions.csv")
        lstm_cov = load_predictions(
            date_dir / "lstm_predictions_cov.csv", strip_suffix="cov"
        )
        xlstm_base = load_predictions(date_dir / "xlstm_predictions.csv")
        xlstm_cov = load_predictions(
            date_dir / "xlstm_predictions_cov.csv", strip_suffix="cov"
        )

        if not lstm_cov and not xlstm_cov:
            print(f"[cov_vs_baseline] skip {d}: no cov predictions")
            continue

        summaries[d] = {}
        if lstm_base and lstm_cov:
            rows = compare_family(lstm_base, lstm_cov, draw)
            summaries[d]["lstm"] = family_summary(rows)
        if xlstm_base and xlstm_cov:
            rows = compare_family(xlstm_base, xlstm_cov, draw)
            summaries[d]["xlstm"] = family_summary(rows)

        # Vote-pool consensus (≥75% configs)
        vote_compare[d] = {}
        for fam_name, base, cov in (
            ("lstm", lstm_base, lstm_cov),
            ("xlstm", xlstm_base, xlstm_cov),
        ):
            if not base or not cov:
                continue
            n_base = max(1, int(len(base) * 0.75))
            n_cov = max(1, int(len(cov) * 0.75))
            pool_b = vote_pool(base, n_base)
            pool_c = vote_pool(cov, n_cov)
            if draw is None:
                continue
            vote_compare[d][fam_name] = {
                "base_size": len(pool_b),
                "base_hits": len(pool_b & draw),
                "cov_size": len(pool_c),
                "cov_hits": len(pool_c & draw),
                "delta": len(pool_c & draw) - len(pool_b & draw),
            }

    md = render_md(dates, summaries, vote_compare)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"[cov_vs_baseline] wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="E98 cov vs baseline comparison report"
    )
    parser.add_argument(
        "--dates",
        type=str,
        nargs="+",
        default=[
            "2026-05-20",
            "2026-05-21",
            "2026-05-22",
            "2026-05-23",
            "2026-05-24",
            "2026-05-25",
        ],
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    return run(args.dates, args.out)


if __name__ == "__main__":
    sys.exit(main())
