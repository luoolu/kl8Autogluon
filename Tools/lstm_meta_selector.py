#!/usr/bin/env python3
"""LSTM/xLSTM meta-selector for KL8 family, config, and number-pool decisions.

The selector is intentionally conservative: it does not try to pick the one
config that will spike today. It evaluates family/top-k rules walk-forward and
uses those rules to rank today's configs and number pools.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple


ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
TRACKER_PATH = FORECAST_ROOT / "_lstm_family_tracker.json"
NUMBER_UNIVERSE = 80


class LSTMConfig(NamedTuple):
    label: str
    hidden: int
    window: int


class DailyChoice(NamedTuple):
    date: str
    picked: list[int]
    max_hits: int


class SelectorEvaluation(NamedTuple):
    n: int
    mean_max: float
    p_ge8: float
    p_ge9: float
    p_ge10: float
    days: list[DailyChoice]


class ConfigSelection(NamedTuple):
    label: str
    ge8_rate: float
    mean: float
    n: int
    numbers: set[int]


class NumberRank(NamedTuple):
    number: int
    score: float
    lstm_top_votes: int = 0
    short_votes: int = 0
    lstm_all_votes: int = 0
    xlstm_votes: int = 0
    high_prob_score: float = 0.0


def parse_lstm_config(label: str) -> LSTMConfig:
    """Parse config labels like ``h256_w50``.

    Some historical tracker rows contain leading spaces, so callers should use
    the normalized label returned here for matching.
    """
    normalized = str(label).strip()
    match = re.fullmatch(r"h(\d+)_w(\d+)", normalized)
    if not match:
        raise ValueError(f"Invalid LSTM config label: {label!r}")
    return LSTMConfig(
        label=normalized,
        hidden=int(match.group(1)),
        window=int(match.group(2)),
    )


def _iter_lstm_day_records(day_entry: dict) -> list[tuple[str, int, int, int]]:
    records: list[tuple[str, int, int, int]] = []
    for item in day_entry.get("lstm", []):
        try:
            cfg = parse_lstm_config(item["config"])
            hit = int(item["hits"])
        except (KeyError, TypeError, ValueError):
            continue
        records.append((cfg.label, cfg.hidden, cfg.window, hit))
    return records


def _family_daymax(
    day_entry: dict,
    dimension: str,
) -> dict[int, int]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for _label, hidden, window, hit in _iter_lstm_day_records(day_entry):
        key = hidden if dimension == "hidden" else window
        grouped[key].append(hit)
    return {key: max(hits) for key, hits in grouped.items()}


def evaluate_family_selector(
    day_summary: dict,
    *,
    dimension: str,
    top_k: int = 1,
    min_history_days: int = 5,
) -> SelectorEvaluation:
    """Walk-forward evaluate hidden/window family selection.

    For each day after ``min_history_days``, families are ranked only from past
    day-level max hits. The score is a lightly shrunken historical ``P(max>=8)``.
    """
    if dimension not in {"hidden", "window"}:
        raise ValueError("dimension must be 'hidden' or 'window'")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    ordered_dates = sorted(day_summary)
    choices: list[DailyChoice] = []
    for i, target_date in enumerate(ordered_dates):
        if i < min_history_days:
            continue

        past_hits: dict[int, list[int]] = defaultdict(list)
        for past_date in ordered_dates[:i]:
            for family, hit in _family_daymax(day_summary[past_date], dimension).items():
                past_hits[family].append(hit)

        scored: list[tuple[float, float, int]] = []
        for family, hits in past_hits.items():
            if len(hits) < min_history_days:
                continue
            ge8 = sum(1 for hit in hits if hit >= 8)
            # Weak Beta-style shrinkage toward uncertainty for tiny samples.
            score = (ge8 + 1.0) / (len(hits) + 4.0)
            scored.append((score, mean(hits), family))
        scored.sort(key=lambda row: (-row[0], -row[1], row[2]))

        picked = [family for _score, _avg, family in scored[:top_k]]
        today_max_by_family = _family_daymax(day_summary[target_date], dimension)
        max_hits = max((today_max_by_family.get(family, 0) for family in picked), default=0)
        choices.append(DailyChoice(date=target_date, picked=picked, max_hits=max_hits))

    hits = [day.max_hits for day in choices]
    n = len(hits)
    if n == 0:
        return SelectorEvaluation(n=0, mean_max=0.0, p_ge8=0.0, p_ge9=0.0, p_ge10=0.0, days=[])
    return SelectorEvaluation(
        n=n,
        mean_max=round(mean(hits), 3),
        p_ge8=round(sum(1 for hit in hits if hit >= 8) / n, 4),
        p_ge9=round(sum(1 for hit in hits if hit >= 9) / n, 4),
        p_ge10=round(sum(1 for hit in hits if hit >= 10) / n, 4),
        days=choices,
    )


def select_top_configs(
    config_stats: dict,
    today_preds: list[tuple[str, set[int]]],
    *,
    k: int = 10,
    min_history: int = 3,
) -> list[ConfigSelection]:
    """Select today's configs by historical ge8 rate, then mean hit."""
    today_map = {parse_lstm_config(label).label: set(nums) for label, nums in today_preds}
    scored: list[ConfigSelection] = []
    for raw_label, nums in today_map.items():
        stats = config_stats.get(raw_label) or config_stats.get(f" {raw_label}")
        if not stats or int(stats.get("n", 0)) < min_history:
            continue
        scored.append(
            ConfigSelection(
                label=raw_label,
                ge8_rate=float(stats.get("ge8_rate", 0.0)),
                mean=float(stats.get("mean", 0.0)),
                n=int(stats.get("n", 0)),
                numbers=nums,
            )
        )
    scored.sort(key=lambda item: (-item.ge8_rate, -item.mean, item.label))
    return scored[:k]


def labels_with_window_at_most(
    today_preds: list[tuple[str, set[int]]],
    max_window: int,
) -> list[str]:
    labels: list[str] = []
    for label, _nums in today_preds:
        try:
            cfg = parse_lstm_config(label)
        except ValueError:
            continue
        if cfg.window <= max_window:
            labels.append(cfg.label)
    return sorted(labels, key=lambda lab: (parse_lstm_config(lab).hidden, parse_lstm_config(lab).window))


def _count_votes(rows: list[tuple[str, set[int]]], labels: set[str] | None = None) -> Counter:
    counter: Counter = Counter()
    for raw_label, nums in rows:
        label = parse_lstm_config(raw_label).label
        if labels is not None and label not in labels:
            continue
        counter.update(nums)
    return counter


def rank_number_pool(
    *,
    today_lstm: list[tuple[str, set[int]]],
    top_config_labels: list[str],
    short_window_labels: list[str],
    today_xlstm: list[tuple[str, set[int]]] | None = None,
    high_prob_scores: dict[int, float] | None = None,
) -> list[NumberRank]:
    """Rank numbers by cross-source agreement.

    LSTM config consensus receives low direct weight because historical notes
    show raw LSTM consensus is weak. Agreement with selected top configs,
    short-window tail configs, high-probability picker scores, and xLSTM
    diversity gets more emphasis.
    """
    today_xlstm = today_xlstm or []
    high_prob_scores = high_prob_scores or {}

    top_labels = {parse_lstm_config(label).label for label in top_config_labels}
    short_labels = {parse_lstm_config(label).label for label in short_window_labels}
    lstm_top = _count_votes(today_lstm, top_labels)
    lstm_short = _count_votes(today_lstm, short_labels)
    lstm_all = _count_votes(today_lstm)
    xlstm_votes: Counter = Counter()
    for _label, nums in today_xlstm:
        xlstm_votes.update(nums)

    max_hp = max(high_prob_scores.values(), default=0.0) or 1.0
    top_den = max(len(top_labels), 1)
    short_den = max(len(short_labels), 1)
    all_den = max(len(today_lstm), 1)
    xlstm_den = max(len(today_xlstm), 1)

    ranked: list[NumberRank] = []
    for number in range(1, NUMBER_UNIVERSE + 1):
        hp_norm = high_prob_scores.get(number, 0.0) / max_hp
        family_support = lstm_all[number] + xlstm_votes[number]
        hp_weight = 2.0 if family_support else 0.3
        score = (
            hp_weight * hp_norm
            + 1.4 * (lstm_top[number] / top_den)
            + 0.8 * (lstm_short[number] / short_den)
            + 0.25 * (xlstm_votes[number] / xlstm_den)
            + 0.2 * (lstm_all[number] / all_den)
        )
        ranked.append(
            NumberRank(
                number=number,
                score=round(score, 6),
                lstm_top_votes=lstm_top[number],
                short_votes=lstm_short[number],
                lstm_all_votes=lstm_all[number],
                xlstm_votes=xlstm_votes[number],
                high_prob_score=float(high_prob_scores.get(number, 0.0)),
            )
        )
    ranked.sort(
        key=lambda row: (
            -row.score,
            -row.lstm_top_votes,
            -row.short_votes,
            -row.xlstm_votes,
            row.number,
        )
    )
    return ranked


def pool_slice(ranked: list[NumberRank], size: int) -> list[int]:
    return sorted(row.number for row in ranked[:size])


def read_prediction_rows(path: Path) -> list[tuple[str, set[int]]]:
    if not path.exists():
        return []
    rows: list[tuple[str, set[int]]] = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            label = row.get("window", "")
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= n <= NUMBER_UNIVERSE:
                    nums.add(n)
            if label and nums:
                rows.append((parse_lstm_config(label).label, nums))
    return rows


def load_high_prob_scores(path: Path) -> dict[int, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    scores: dict[int, float] = {}
    for row in data.get("score_table", []):
        try:
            scores[int(row["number"])] = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
    return scores


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _fmt_nums(numbers: list[int]) -> str:
    return ", ".join(f"{n:02d}" for n in numbers)


def build_report(
    date_str: str,
    tracker: dict,
    today_lstm: list[tuple[str, set[int]]],
    today_xlstm: list[tuple[str, set[int]]],
    high_prob_scores: dict[int, float],
) -> tuple[str, dict]:
    day_summary = tracker.get("day_summary", {})
    config_stats = tracker.get("lstm_configs", {})

    hidden_eval = {
        top_k: evaluate_family_selector(
            day_summary, dimension="hidden", top_k=top_k, min_history_days=5
        )
        for top_k in (1, 2, 3)
    }
    window_eval = {
        top_k: evaluate_family_selector(
            day_summary, dimension="window", top_k=top_k, min_history_days=5
        )
        for top_k in (1, 2, 3)
    }
    top_configs = select_top_configs(config_stats, today_lstm, k=10, min_history=3)
    short_w10 = labels_with_window_at_most(today_lstm, 10)
    ranked = rank_number_pool(
        today_lstm=today_lstm,
        top_config_labels=[cfg.label for cfg in top_configs],
        short_window_labels=short_w10,
        today_xlstm=today_xlstm,
        high_prob_scores=high_prob_scores,
    )

    pool10 = pool_slice(ranked, 10)
    pool15 = pool_slice(ranked, 15)
    pool20 = pool_slice(ranked, 20)

    payload = {
        "date": date_str,
        "hidden_family_wf": {str(k): hidden_eval[k]._asdict() for k in hidden_eval},
        "window_family_wf": {str(k): window_eval[k]._asdict() for k in window_eval},
        "top_configs": [cfg.label for cfg in top_configs],
        "short_w10": short_w10,
        "pool10": pool10,
        "pool15": pool15,
        "pool20": pool20,
        "top25_ranked_numbers": [rank._asdict() for rank in ranked[:25]],
    }

    lines = [
        f"# LSTM Meta Selector — {date_str}",
        "",
        "## Family Selector Walk-Forward",
        "",
        "| dimension | top-k | n | mean max | P(>=8) | P(>=9) | P(>=10) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dimension, table in (("hidden", hidden_eval), ("window", window_eval)):
        for top_k, result in table.items():
            lines.append(
                f"| {dimension} | {top_k} | {result.n} | {result.mean_max:.2f} | "
                f"{_pct(result.p_ge8)} | {_pct(result.p_ge9)} | {_pct(result.p_ge10)} |"
            )

    lines.extend(
        [
            "",
            "## Today's Config Rule",
            "",
            "- Stable layer: Top-10 configs by historical ge8_rate.",
            "- Tail layer: all LSTM configs with window <= 10.",
            "- xLSTM: low-weight diversity input only until it has enough history.",
            "",
            "### Top-10 Configs",
            "",
        ]
    )
    for idx, cfg in enumerate(top_configs, 1):
        lines.append(
            f"{idx}. `{cfg.label}` n={cfg.n} ge8={cfg.ge8_rate:.1%} mean={cfg.mean:.2f}"
        )

    lines.extend(
        [
            "",
            "### Short Window Tail Configs",
            "",
            "`" + ", ".join(short_w10) + "`",
            "",
            "## Number Pools",
            "",
            f"- Pool-10: `{_fmt_nums(pool10)}`",
            f"- Pool-15: `{_fmt_nums(pool15)}`",
            f"- Pool-20: `{_fmt_nums(pool20)}`",
            "",
            "## Top 25 Number Scores",
            "",
            "| rank | number | score | top10 votes | short votes | all LSTM | xLSTM | high_prob |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, rank in enumerate(ranked[:25], 1):
        lines.append(
            f"| {idx} | {rank.number:02d} | {rank.score:.3f} | {rank.lstm_top_votes} | "
            f"{rank.short_votes} | {rank.lstm_all_votes} | {rank.xlstm_votes} | "
            f"{rank.high_prob_score:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Do not use this as a single-config oracle; the supported edge is family/top-k level.",
            "- Pool-15 is the aggressive shrink pool. Pool-20 is the safer inspection pool.",
            "- 10/10 and 15/10 remain extreme-tail targets, not daily expectation targets.",
        ]
    )
    return "\n".join(lines), payload


def run(date_str: str, *, write: bool = False) -> tuple[str, dict]:
    tracker = json.loads(TRACKER_PATH.read_text())
    date_dir = FORECAST_ROOT / date_str
    today_lstm = read_prediction_rows(date_dir / "lstm_predictions.csv")
    today_xlstm = read_prediction_rows(date_dir / "xlstm_predictions.csv")
    high_prob_scores = load_high_prob_scores(date_dir / "high_prob_report.json")
    report, payload = build_report(
        date_str=date_str,
        tracker=tracker,
        today_lstm=today_lstm,
        today_xlstm=today_xlstm,
        high_prob_scores=high_prob_scores,
    )
    if write:
        date_dir.mkdir(parents=True, exist_ok=True)
        (date_dir / "LSTM_META_SELECTOR.md").write_text(report + "\n", encoding="utf-8")
        (date_dir / "lstm_meta_selector.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report, payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="Forecast date, e.g. 2026-04-24")
    parser.add_argument("--write", action="store_true", help="Write report files into Forecasted/kl8/DATE")
    args = parser.parse_args()
    report, _payload = run(args.date, write=args.write)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
