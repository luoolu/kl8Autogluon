import contextlib
import importlib.util
import io
import json
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

# The package import is the module object that signal_health_monitor / we_grid_picker
# import too, so patches on it reach them; load_accuracy_first_module() below loads a
# second, private copy for the pure-function tests.
import Tools.accuracy_first_engine as canonical_engine
import Tools.jackpot_combo_tracker as jackpot_combo_tracker
import Tools.signal_health_monitor as signal_health_monitor
import Tools.we_grid_picker as we_grid_picker


def load_accuracy_first_module():
    module_path = (
        Path(__file__).resolve().parents[1] / "Tools" / "accuracy_first_engine.py"
    )
    spec = importlib.util.spec_from_file_location("accuracy_first_engine", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAccuracyFirstEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_accuracy_first_module()

    def test_find_signal_match_handles_truncated_cq_model_names(self):
        all_signals = {
            "CQ_ChronosWithRegressor[bolt_small]_ge5": {11, 22},
            "CQ_DirectTabular_ge6": {3, 4},
        }

        matched = self.mod.find_signal_match("CQ_ChronosWithRegressor_ge5", all_signals)

        self.assertEqual(matched, "CQ_ChronosWithRegressor[bolt_small]_ge5")

    def test_tier_rule_descriptions_are_centralized(self):
        dates = pd.date_range("2025-01-01", periods=120, freq="D")
        df = pd.DataFrame({"date": dates})

        self.assertEqual(self.mod.DEFAULT_BACKTEST_PERIODS, 100)
        self.assertEqual(
            self.mod.resolve_backtest_start_date(df, periods=100), "2025-01-21"
        )
        # v6.6.0: S threshold was lowered from 8 to 6 for wider coverage
        self.assertEqual(self.mod.TIER_RULES["S"]["min_calibrated"], 6)
        self.assertEqual(self.mod.TIER_RULES["S"]["min_confirmations"], 2)
        self.assertEqual(self.mod.describe_tier_rule("S"), "校准分>=6 且 2+维确认")
        self.assertEqual(self.mod.describe_tier_rule("A"), "校准分>=2 且 2+维确认")

    def test_summarize_strategy_results_tracks_eligible_days_and_exact_p_value(self):
        records = [
            {"date": "2026-03-01", "pool": 2, "hits": 1, "prec": 0.5},
            {"date": "2026-03-03", "pool": 3, "hits": 2, "prec": 2 / 3},
        ]

        summary = self.mod.summarize_strategy_results(records, eligible_days=4)

        self.assertEqual(summary["days"], 2)
        self.assertEqual(summary["eligible_days"], 4)
        self.assertAlmostEqual(summary["coverage"], 0.5)
        self.assertAlmostEqual(summary["avg_pool"], 2.5)
        self.assertEqual(summary["total_hits"], 3)
        self.assertEqual(summary["total_pool"], 5)
        self.assertAlmostEqual(summary["expected_hits"], 1.25)
        self.assertIn("p_value_exact", summary)
        self.assertGreaterEqual(summary["p_value_exact"], 0.0)
        self.assertLessEqual(summary["p_value_exact"], 1.0)

    # ── v6.3.0: normalize_rank_scores tiebreaker tests ──

    def test_normalize_rank_scores_no_tiebreaker_all_half(self):
        """Without tiebreaker, unseen numbers get 0.5 (old behavior preserved)."""
        scores = {5: 3.0, 50: 1.0}
        result = self.mod.normalize_rank_scores(scores)
        self.assertEqual(result[5], 1.0)  # highest ranked
        self.assertEqual(result[50], 0.0)  # lowest ranked
        self.assertEqual(result[1], 0.5)  # unseen → 0.5
        self.assertEqual(result[80], 0.5)

    def test_normalize_rank_scores_with_tiebreaker_breaks_ties(self):
        """With tiebreaker, unseen numbers spread across [-0.5, -0.01]."""
        scores = {5: 3.0, 50: 1.0}
        tb = {n: n / 80.0 for n in range(1, 81)}  # linear tiebreaker
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # Scored numbers still use rank normalization
        self.assertEqual(result[5], 1.0)
        self.assertEqual(result[50], 0.0)
        # Unseen numbers should NOT all be 0.5
        unseen_vals = [result[n] for n in range(1, 81) if n not in scores]
        self.assertFalse(all(v == 0.5 for v in unseen_vals))
        # All unseen values in [-0.5, -0.01] (below scored range)
        for v in unseen_vals:
            self.assertGreaterEqual(v, -0.5 - 1e-9)
            self.assertLessEqual(v, -0.01 + 1e-9)
        # All scored numbers rank above all unseen numbers
        min_scored = min(result[5], result[50])
        max_unseen = max(unseen_vals)
        self.assertGreater(
            min_scored, max_unseen, "Scored numbers must always rank above unseen"
        )

    def test_normalize_rank_scores_tiebreaker_zone_balance(self):
        """Critical: sparse scores + tiebreaker must not bias toward zone 1-20."""
        scores = {12: 3.0, 33: 2.0, 55: 1.5, 70: 1.0}
        # Uniform-ish tiebreaker (simulating cross_family)
        import random

        rng = random.Random(42)
        tb = {n: rng.random() for n in range(1, 81)}
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # Sort by score descending, take top 20
        top20 = sorted(range(1, 81), key=lambda n: -result[n])[:20]
        zones = [0] * 4
        for n in top20:
            zones[(n - 1) // 20] += 1
        # No zone should have more than 10 of 20 (50%)
        for i, count in enumerate(zones):
            self.assertLessEqual(
                count,
                10,
                f"Zone {i * 20 + 1}-{(i + 1) * 20} has {count}/20 — bias detected",
            )

    def test_normalize_rank_scores_empty_scores_with_tiebreaker(self):
        """Empty score_map + tiebreaker → all values in [0.25, 0.75]."""
        tb = {n: n for n in range(1, 81)}
        result = self.mod.normalize_rank_scores({}, tiebreaker=tb)
        self.assertEqual(len(result), 80)
        self.assertAlmostEqual(result[1], 0.25, places=3)
        self.assertAlmostEqual(result[80], 0.75, places=3)

    def test_normalize_rank_scores_identical_tiebreaker_values(self):
        """All tiebreaker values same → unseen all get same value, no division by zero."""
        scores = {10: 5.0}
        tb = {n: 0.3 for n in range(1, 81)}
        result = self.mod.normalize_rank_scores(scores, tiebreaker=tb)
        # All unseen should get identical value
        unseen_vals = {result[n] for n in range(1, 81) if n != 10}
        self.assertEqual(len(unseen_vals), 1, "All unseen should be identical")
        # Scored number (0.5) should rank ABOVE unseen (negative)
        self.assertGreater(result[10], list(unseen_vals)[0])

    def test_normalize_rank_scores_empty_all(self):
        """Empty scores + no tiebreaker → all 0.5."""
        result = self.mod.normalize_rank_scores({})
        self.assertTrue(all(v == 0.5 for v in result.values()))
        self.assertEqual(len(result), 80)

    # ── report honesty: neutral labels instead of confidence claims ──

    def test_tier_labels_are_neutral_rank_labels(self):
        """S/A/B name the level of model agreement, not how sure a hit is."""
        labels = {tier: self.mod.TIER_RULES[tier]["label"] for tier in ("S", "A", "B")}
        self.assertEqual(
            labels,
            {"S": "模型一致度最高", "A": "模型一致度较高", "B": "模型一致度一般"},
        )

    def test_describe_vs_baseline_only_compares_with_25_percent(self):
        """One-day labels compare with the random baseline: no 28%/35% tiers."""
        self.assertEqual(self.mod.describe_vs_baseline(2, 5), "高于25%基线")
        # 30% used to be labelled "符合预期" (the old >=28% tier)
        self.assertEqual(self.mod.describe_vs_baseline(3, 10), "高于25%基线")
        self.assertEqual(self.mod.describe_vs_baseline(5, 20), "等于25%基线")
        self.assertEqual(self.mod.describe_vs_baseline(1, 5), "低于25%基线")
        self.assertEqual(self.mod.describe_vs_baseline(0, 1), "低于25%基线")


# ── report text, rendered end to end on synthetic data (no training) ──

_SYNTH_MODELS = [
    "WeightedEnsemble",
    "TemporalFusionTransformer",
    "DeepAR",
    "Chronos2SmallFineTuned",
    "AutoETS",
    "DynamicOptimizedTheta",
    "Toto2",
    "Chronos2",
    "DirectTabular",
    "RecursiveTabular",
    "SeasonalNaive",
]
_SYNTH_QUANTILES = ["mean"] + [f"0.{i}" for i in range(1, 10)]
_TARGET_COLS = [f"num_{i}" for i in range(1, 21)]
_CLAIM_KEYS = ("CM_q0.6_ge8", "WC_q0.6_ge7", "OVERDUE_ge8")

# Literals the report used to print; forward data contradicts them (2026-11 audit).
_STALE_LITERALS = (
    # named in the audit brief
    "Conformal",
    "lift",
    "34.7%",
    "回测29%",
    "强推荐日",
    # lift claims, star ratings, spending advice
    "E51 winner",
    "选9 ★★★",
    "¥200",
    "建议使用",
    "加仓",
    # literal hit-rate column, AVOID advice, day-confidence labels, S★ backtest rates
    "校准命中率",
    "] AVOID",
    "应回避",
    "今日置信",
    "今日信心",
    "推荐日",
    "高置信日",
    "42.2%",
    "50.5%",
    "AUC",
    # frequency claims and the WF% column
    "每34天",
    "每8天",
    "每6天",
    "WF%",
    # in-sample "validated" claims
    "独立有效信号",
    "已验证有效",
    "S级精度",
    "27.95%",
    "下一天=",
    "p=0.0004",
    # fake backtest density table
    "预期密度",
    "基于回测",
    # confidence tier labels and the 28% "as expected" threshold
    "极高确信",
    "A级: 高确信",
    "中确信",
    "最高确信",
    "符合预期",
    "出色",
)


def _synthetic_history(
    last_date: str, n_days: int = 130, seed: int = 7
) -> pd.DataFrame:
    """Seeded uniform draws (20 of 80), one per day, ending at ``last_date``."""
    rng = random.Random(seed)
    start = date.fromisoformat(last_date) - timedelta(days=n_days - 1)
    rows = []
    for offset in range(n_days):
        row = {
            "issue": 2026001 + offset,
            "date": pd.Timestamp(start + timedelta(days=offset)),
        }
        row.update(zip(_TARGET_COLS, sorted(rng.sample(range(1, 81), 20)), strict=True))
        rows.append(row)
    return pd.DataFrame(rows)


def _write_synthetic_predictions(
    pred_dir: Path, date_str: str, n_agree: int, shift: int
) -> None:
    """Write predictions.csv: the first ``n_agree`` models agree, the rest do not.

    Position ``ci`` of a row holds ``1 + 4*ci + offset`` (offset 0..3), so every row
    is 20 distinct numbers. The first ten positions of each ``mean`` row copy the
    q0.6 row; with full agreement the q0.6 numbers then get two vote counts
    (33 -> "HV", 22 -> "甜蜜区"), so both report branches are rendered.
    """
    rows = []
    for model_idx, model in enumerate(_SYNTH_MODELS):
        deviation = 0 if model_idx < n_agree else 1 + model_idx % 3
        for q_idx, quantile in enumerate(_SYNTH_QUANTILES):
            row = {"model": model, "quantile": quantile}
            for ci in range(20):
                effective_q = 6 if (q_idx == 0 and ci < 10) else q_idx
                row[f"number_{ci + 1}"] = (
                    1 + 4 * ci + (effective_q + shift + deviation) % 4
                )
            rows.append(row)
    out_dir = pred_dir / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)


def _render_report(target: str, n_agree: int) -> tuple[str, dict[str, dict]]:
    """Run ``generate_report(save=False)`` in a temp sandbox.

    Returns the captured report text and, for the 5.5b table, what the signal-health
    monitor itself reports for the 30-day window (read before the sandbox is removed).
    """
    target_day = date.fromisoformat(target)
    prev_day = (target_day - timedelta(days=1)).isoformat()
    prev_day_2 = (target_day - timedelta(days=2)).isoformat()
    history = _synthetic_history(prev_day)
    with tempfile.TemporaryDirectory() as tmp:
        pred_dir = Path(tmp)
        for day, shift in ((target, 0), (prev_day, 1), (prev_day_2, 2)):
            _write_synthetic_predictions(pred_dir, day, n_agree, shift)
        # Yesterday's report with known hit counts: 1/1, 2/5, 0/10, 5/20, 3/10, 4/20.
        drawn = sorted(canonical_engine.get_actual(history, _TARGET_COLS, prev_day))
        missed = [n for n in range(1, 81) if n not in drawn]
        prev_report = {
            "tier_S": drawn[:1],
            "top5": drawn[:2] + missed[:3],
            "top10": missed[:10],
            "top20": drawn[:5] + missed[:15],
            "calibrated_combo": [{"numbers": drawn[:3] + missed[:7]}],
            "calibrated_combo_n9": [{"numbers": drawn[:2] + missed[:7]}],
            "grid_picks": {
                "grid_10": drawn[:3] + missed[:7],
                "grid_20": drawn[:4] + missed[:16],
            },
        }
        (pred_dir / prev_day / "daily_report.json").write_text(
            json.dumps(prev_report), encoding="utf-8"
        )

        captured = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(canonical_engine, "PRED_DIR", pred_dir)
            )
            stack.enter_context(mock.patch.object(we_grid_picker, "PRED_DIR", pred_dir))
            stack.enter_context(
                mock.patch.object(
                    canonical_engine,
                    "load_data",
                    lambda: (history.copy(), list(_TARGET_COLS)),
                )
            )
            # The jackpot block is rendered (and its tracker file written) by another
            # module: keep it out of the sandbox.
            stack.enter_context(
                mock.patch.object(
                    jackpot_combo_tracker, "render_markdown", lambda _day: ""
                )
            )
            stack.enter_context(contextlib.redirect_stdout(captured))
            canonical_engine.generate_report(target, save=False)
        tracker_path = pred_dir / "_signal_health_tracker.json"
        forward = {
            key: signal_health_monitor.compute_signal_rolling_p(
                key, tracker_path, window=30
            )
            for key in _CLAIM_KEYS
        }
    return captured.getvalue(), forward


class TestReportTextHonesty(unittest.TestCase):
    """The report body prints computed numbers, not contradicted in-sample literals."""

    @classmethod
    def setUpClass(cls):
        # 2026-03-14 is a Saturday; all models agree -> CM/WC fire, S★ block renders.
        cls.consensus_text, cls.consensus_forward = _render_report(
            "2026-03-14", n_agree=len(_SYNTH_MODELS)
        )
        # 2026-03-10 is a Tuesday; no agreement -> no S/A tier, no triggered signal.
        cls.no_signal_text, _ = _render_report("2026-03-10", n_agree=0)
        cls.scenarios = {
            "consensus": cls.consensus_text,
            "no_signal": cls.no_signal_text,
        }

    def test_fixtures_reach_the_branches_that_carried_the_claims(self):
        self.assertIn("**S★+级 [20个]**", self.consensus_text)
        self.assertIn("**S★+HV(≥25票) [10个]**", self.consensus_text)
        self.assertIn("### S★+甜蜜区精选 [10个]", self.consensus_text)
        self.assertIn("**逆势坚挺(falling) [10个]**", self.consensus_text)
        self.assertIn("(今日无S级号码 — 模型分歧较大)", self.no_signal_text)
        for name, text in self.scenarios.items():
            with self.subTest(scenario=name):
                self.assertIn("## 6. 前日预测验证 (", text)
                self.assertIn("## 7. 日间分位变动信号 (", text)
                self.assertIn("## 11. 稳定选号池", text)
                self.assertIn("### WE固定18格子号码", text)
                self.assertIn("### E14密度策略S5c", text)

    def test_report_text_has_no_stale_edge_literals(self):
        for name, text in self.scenarios.items():
            for literal in _STALE_LITERALS:
                with self.subTest(scenario=name, literal=literal):
                    self.assertNotIn(literal, text)

    def test_signal_sections_list_todays_numbers_without_rates(self):
        text = self.consensus_text
        self.assertIn("**今日触发信号**: CM_q0.6_ge8, WC_q0.6_ge7", text)
        self.assertIn("**今日触发信号**: 无", self.no_signal_text)
        self.assertIn("| 信号 | 今日号码 |", text)
        self.assertRegex(text, r"(?m)^\| CM_q0\.8_ge7 \| \[[0-9, ]+\] \|$")
        self.assertRegex(text, r"(?m)^- CM_q0\.7_ge7: \[[0-9, ]+\]$")
        self.assertIn("### S★级 (Ultra-S) — 20个号码", text)
        self.assertRegex(text, r"(?m)^\*\*S★\+HV\(≥25票\) \[10个\]\*\*: \[[0-9, ]+\]$")
        self.assertRegex(
            text, r"(?m)^\*\*逆势坚挺\(falling\) \[10个\]\*\*: \[[0-9, ]+\]$"
        )

    def test_tier_headings_use_neutral_rank_labels(self):
        self.assertIn(
            "### A级: 模型一致度较高 (校准分>=2 且 2+维确认) — 0个号码",
            self.consensus_text,
        )
        self.assertIn("### B级: 模型一致度一般 — ", self.consensus_text)
        self.assertIn(
            "### S级: 模型一致度最高 (校准分>=6 且 2+维确认) — 0个号码",
            self.no_signal_text,
        )

    def test_yesterday_verification_compares_with_25_percent_baseline(self):
        for name, text in self.scenarios.items():
            with self.subTest(scenario=name):
                self.assertRegex(
                    text, r"\| S级 \| 1个 \| 1\(.*\) \| 100\.0% \| 高于25%基线 \|"
                )
                self.assertRegex(
                    text, r"\| Top-5 \| 5个 \| 2\(.*\) \| 40\.0% \| 高于25%基线 \|"
                )
                self.assertIn("| Top-10 | 10个 | 0(-) | 0.0% | 低于25%基线 |", text)
                self.assertRegex(
                    text, r"\| Top-20 \| 20个 \| 5\(.*\) \| 25\.0% \| 等于25%基线 \|"
                )
                self.assertRegex(
                    text, r"\| Grid-10 \| 10个 \| 3\(.*\) \| 30\.0% \| 高于25%基线 \|"
                )
                self.assertRegex(
                    text, r"\| Grid-20 \| 20个 \| 4\(.*\) \| 20\.0% \| 低于25%基线 \|"
                )
                self.assertIn("| Calibrated_combo P=25 选9 | 1 组×9 |", text)

    def test_pool_sections_keep_numbers_and_state_exact_expectation(self):
        for name, text in self.scenarios.items():
            with self.subTest(scenario=name):
                self.assertRegex(text, r"(?m)^- \*\*WE固定10\*\*: [0-9, ]+$")
                self.assertRegex(text, r"(?m)^- \*\*Pool-20→10\*\*: [0-9, ]+$")
                self.assertIn(
                    "| # | 格子 | 号码 |\n|----|------|------|\n| 1 | q0.4×#14 | **",
                    text,
                )
                self.assertIn("**期望命中 (均匀开奖: 0.25×号码数):**", text)
                self.assertIn("| Top-20(20) | 5.00个 |", text)
                self.assertIn("| Top-25(25) | 6.25个 |", text)
                self.assertIn("| Top-30(30) | 7.50个 |", text)
                self.assertRegex(
                    text, r"(?m)^#### 选9 calibrated_combo q0\.6_ge8 — \d+ 组 × 9$"
                )
                self.assertRegex(
                    text, r"(?m)^#### 选10 calibrated_combo q0\.6_ge8 — \d+ 组 × 10$"
                )
        # Only the no-signal fixture has cells that hit two days running.
        self.assertRegex(
            self.no_signal_text, r"(?m)^Hot2排除 \(\d+格子\): ~~[0-9, ]+~~ \(连热2天\)$"
        )

    def test_claim_vs_forward_table_reads_prec_key(self):
        """5.5b shows the monitor's ``prec`` value (the old key lookup printed 0.0%)."""
        table = self.consensus_text.split("### 5.5b", 1)[1].split("\n> ", 1)[0]
        for key in _CLAIM_KEYS:
            with self.subTest(signal=key):
                stats = self.consensus_forward[key]
                self.assertGreater(
                    stats["prec"], 0.0, "fixture must give a non-zero forward precision"
                )
                row = next(
                    line for line in table.splitlines() if line.startswith(f"| {key} |")
                )
                self.assertIn(
                    f"| {stats['prec'] * 100:.1f}% (n={stats['active_days']}, 30天) |",
                    row,
                )


if __name__ == "__main__":
    unittest.main()
