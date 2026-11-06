"""Tests for Tools/kl8_meta_predictor.py — confidence-gated meta-predictor.

Follows the plan in the 2026-04-20 TDD session: loaders → features → scorer → CLI.
Uses unittest (matches existing project convention in test_accuracy_first_engine.py).
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "Tools" / "kl8_meta_predictor.py"
    spec = importlib.util.spec_from_file_location("kl8_meta_predictor", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ─────────────────────────── fixture helpers ───────────────────────────

MODELS_8 = [
    "TemporalFusionTransformer",
    "ChronosWithRegressor",
    "Chronos2SmallFineTuned",
    "Chronos2",
    "DirectTabular",
    "DeepAR",
    "SeasonalNaive",
    "RecursiveTabular",
]
QUANTILES = ["mean", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]


def _make_predictions_csv(
    path: Path,
    *,
    models: list[str] = MODELS_8 + ["WeightedEnsemble"],
    quantiles: list[str] = QUANTILES,
    number_by_model_q: dict[tuple[str, str], list[int]] | None = None,
    include_out_of_range: bool = False,
) -> None:
    """Write a predictions.csv matching the real schema."""
    rows = []
    for m in models:
        for q in quantiles:
            if number_by_model_q and (m, q) in number_by_model_q:
                nums = list(number_by_model_q[(m, q)])
            else:
                # Default spread: 20 evenly spaced numbers 1..77
                nums = list(range(1, 81, 4))[:20]
            if include_out_of_range and m == "SeasonalNaive" and q == "0.1":
                nums = [-2, -1, 0] + nums[3:]
            row = {
                "model": m,
                "preset": "high_quality",
                "timestamp": "2026-04-20 05:08:58",
                "quantile": q,
            }
            for i, n in enumerate(nums[:20], start=1):
                row[f"number_{i}"] = n
            rows.append(row)
    cols = ["model", "preset", "timestamp", "quantile"] + [f"number_{i}" for i in range(1, 21)]
    pd.DataFrame(rows)[cols].to_csv(path, index=False)


def _make_truth_csv(path: Path, rows: list[tuple[str, list[int]]]) -> None:
    """Write a minimal kl8_data.csv with issue, date, num_1..20, extra_1..80."""
    out = []
    for issue, (date, nums) in enumerate(rows, start=2020001):
        assert len(nums) == 20
        r = {"issue": issue, "date": date}
        for i, n in enumerate(nums, start=1):
            r[f"num_{i}"] = f"{n:02d}"
        for i in range(1, 81):
            r[f"extra_{i}"] = 0
        out.append(r)
    cols = ["issue", "date"] + [f"num_{i}" for i in range(1, 21)] + [f"extra_{i}" for i in range(1, 81)]
    pd.DataFrame(out)[cols].to_csv(path, index=False)


# ─────────────────────────── constants ───────────────────────────


class TestConstants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_weighted_ensemble_excluded(self):
        self.assertIn("WeightedEnsemble", self.mod.EXCLUDE_MODELS)

    def test_valid_numbers_is_1_to_80(self):
        self.assertEqual(min(self.mod.VALID_NUMBERS), 1)
        self.assertEqual(max(self.mod.VALID_NUMBERS), 80)
        self.assertEqual(len(self.mod.VALID_NUMBERS), 80)

    def test_version_string_present(self):
        self.assertIsInstance(self.mod.META_VERSION, str)
        self.assertTrue(self.mod.META_VERSION.startswith("v"))

    def test_payout_ceiling_disclaimer_uses_measured_rate(self):
        self.assertIn("57.5", self.mod.CEILING_DISCLAIMER)  # E139, not the old 71%


# ─────────────────────────── loaders ───────────────────────────


class TestLoadPredictions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_returns_long_dataframe(self):
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "Forecasted" / "kl8"
            day_dir = pred_dir / "2026-04-20"
            day_dir.mkdir(parents=True)
            _make_predictions_csv(day_dir / "predictions.csv")
            df = self.mod.load_predictions("2026-04-20", pred_dir=pred_dir)

        self.assertGreater(len(df), 0)
        self.assertSetEqual(set(df.columns), {"model", "quantile", "number"})
        # All numbers in [1, 80]
        self.assertTrue(df["number"].between(1, 80).all())

    def test_weighted_ensemble_excluded_from_output(self):
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "Forecasted" / "kl8"
            day_dir = pred_dir / "2026-04-20"
            day_dir.mkdir(parents=True)
            _make_predictions_csv(day_dir / "predictions.csv")
            df = self.mod.load_predictions("2026-04-20", pred_dir=pred_dir)

        self.assertNotIn("WeightedEnsemble", df["model"].unique())
        # 8 base models expected
        self.assertEqual(len(df["model"].unique()), 8)

    def test_out_of_range_clamped_to_bounds(self):
        """SeasonalNaive q0.1 often produces negatives — must not crash, must clamp/drop."""
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "Forecasted" / "kl8"
            day_dir = pred_dir / "2026-04-20"
            day_dir.mkdir(parents=True)
            _make_predictions_csv(day_dir / "predictions.csv", include_out_of_range=True)
            df = self.mod.load_predictions("2026-04-20", pred_dir=pred_dir)

        # Every number is in [1, 80] even for the corrupted SeasonalNaive q0.1 row
        self.assertTrue(df["number"].between(1, 80).all())

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "Forecasted" / "kl8"
            with self.assertRaises(FileNotFoundError):
                self.mod.load_predictions("2099-01-01", pred_dir=pred_dir)

    def test_quantile_stored_as_string(self):
        with tempfile.TemporaryDirectory() as td:
            pred_dir = Path(td) / "Forecasted" / "kl8"
            day_dir = pred_dir / "2026-04-20"
            day_dir.mkdir(parents=True)
            _make_predictions_csv(day_dir / "predictions.csv")
            df = self.mod.load_predictions("2026-04-20", pred_dir=pred_dir)
        # quantile 'mean' and numeric 0.1..0.9 all as str
        self.assertIn("mean", df["quantile"].unique())
        self.assertIn("0.6", df["quantile"].unique())


class TestLoadGroundTruth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_returns_sorted_20_ints(self):
        with tempfile.TemporaryDirectory() as td:
            data_file = Path(td) / "kl8_data.csv"
            _make_truth_csv(
                data_file,
                [
                    ("2026-04-19", [11, 13, 14, 15, 18, 23, 30, 34, 36, 37, 39, 53, 56, 58, 63, 64, 70, 72, 73, 80]),
                ],
            )
            out = self.mod.load_ground_truth("2026-04-19", data_file=data_file)

        self.assertIsInstance(out, frozenset)
        self.assertEqual(len(out), 20)
        self.assertTrue(all(1 <= n <= 80 for n in out))
        self.assertIn(11, out)
        self.assertIn(80, out)

    def test_missing_date_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            data_file = Path(td) / "kl8_data.csv"
            _make_truth_csv(
                data_file,
                [("2026-04-19", list(range(1, 21)))],
            )
            self.assertIsNone(self.mod.load_ground_truth("2099-01-01", data_file=data_file))


# ─────────────────────────── features ───────────────────────────


def _make_history_df(rows: list[tuple[str, list[int]]]) -> pd.DataFrame:
    """Make a draw-history DataFrame with `date` + num_1..num_20 columns."""
    records = []
    for date, nums in rows:
        assert len(nums) == 20
        r = {"date": pd.Timestamp(date)}
        for i, n in enumerate(nums, start=1):
            r[f"num_{i}"] = int(n)
        records.append(r)
    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


class TestFeatureBuilders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_cm_count_at_quantile(self):
        # 3 models list number 5 at q=0.6; other numbers 0 models.
        pred_long = pd.DataFrame(
            [
                {"model": "TemporalFusionTransformer", "quantile": "0.6", "number": 5},
                {"model": "DeepAR", "quantile": "0.6", "number": 5},
                {"model": "Chronos2", "quantile": "0.6", "number": 5},
                {"model": "TemporalFusionTransformer", "quantile": "0.6", "number": 10},
            ]
        )
        counts = self.mod.cm_count_at_quantile(pred_long, "0.6")
        self.assertEqual(counts[5], 3)
        self.assertEqual(counts[10], 1)
        self.assertEqual(counts[22], 0)  # not present
        self.assertEqual(len(counts), 80)

    def test_quantile_span_returns_lowest_q_with_ge4_models(self):
        rows = []
        # number 7: appears in 4 models at q=0.3, and also at q=0.6+
        for m in ["TemporalFusionTransformer", "DeepAR", "Chronos2", "DirectTabular"]:
            rows.append({"model": m, "quantile": "0.3", "number": 7})
            rows.append({"model": m, "quantile": "0.6", "number": 7})
        # number 15: only appears at q=0.8 in 4 models
        for m in ["TemporalFusionTransformer", "DeepAR", "Chronos2", "DirectTabular"]:
            rows.append({"model": m, "quantile": "0.8", "number": 15})
        # number 99: never (out of range, will be ignored)
        span = self.mod.quantile_span(pd.DataFrame(rows))
        self.assertEqual(span[7], 3)  # 0.3 → index 3
        self.assertEqual(span[15], 8)  # 0.8 → index 8
        self.assertEqual(span[50], 10)  # never reaches ge4 → 10 (sentinel "low confidence")

    def test_recency_gap_clipped_to_30(self):
        # number 5 drawn on 2026-04-10, 9 days ago
        hist = _make_history_df(
            [
                ("2026-04-10", [5] + list(range(20, 39))),
                ("2026-04-15", list(range(40, 60))),
            ]
        )
        gap = self.mod.recency_gap(hist, target_date="2026-04-19", max_gap=30)
        self.assertEqual(gap[5], 9)  # 2026-04-19 - 2026-04-10
        # number 40 was drawn on 2026-04-15, 4 days ago
        self.assertEqual(gap[40], 4)
        # number 1 never drawn → clipped to 30
        self.assertEqual(gap[1], 30)

    def test_hot_60_normalised(self):
        # number 3 hits 2x in 3 draws → hot_rate = 2/3
        hist = _make_history_df(
            [
                ("2026-04-17", [3] + list(range(20, 39))),
                ("2026-04-18", list(range(40, 60))),
                ("2026-04-19", [3] + list(range(61, 80))),
            ]
        )
        hot = self.mod.hot_window_rate(hist, target_date="2026-04-20", window=60)
        self.assertAlmostEqual(hot[3], 2 / 3, places=5)
        self.assertAlmostEqual(hot[40], 1 / 3, places=5)
        self.assertAlmostEqual(hot[80], 0.0)

    def test_dow_factor_beta_prior_regularised(self):
        # Target day = Monday (2026-04-20). Number 7 drawn on 2 Mondays and 0 other days.
        hist = _make_history_df(
            [
                ("2026-04-06", [7] + list(range(20, 39))),  # Mon
                ("2026-04-13", [7] + list(range(20, 39))),  # Mon
                ("2026-04-07", list(range(40, 60))),  # Tue
            ]
        )
        dow = self.mod.dow_factor(hist, target_date="2026-04-20", prior_a=5, prior_b=5)
        # For 7 on Mondays: 2 hits / 2 mondays. With β(5,5): (2+5)/(2+10) = 7/12
        self.assertAlmostEqual(dow[7], 7 / 12, places=5)
        # For 40 on Mondays: 0 hits / 2 mondays. (0+5)/(2+10) = 5/12
        self.assertAlmostEqual(dow[40], 5 / 12, places=5)

    def test_build_feature_matrix_shape(self):
        pred_long = pd.DataFrame(
            [
                {"model": m, "quantile": q, "number": 5}
                for m in MODELS_8[:3]
                for q in ["0.5", "0.6", "0.8", "mean"]
            ]
        )
        hist = _make_history_df(
            [("2026-04-19", list(range(1, 21)))]
        )
        fm = self.mod.build_feature_matrix(
            target_date="2026-04-20",
            pred_long=pred_long,
            history_df=hist,
            position_templates=None,  # optional feature disabled
        )
        self.assertEqual(len(fm), 80)
        self.assertIn("cm_q0_6", fm.columns)
        self.assertIn("cm_q0_8", fm.columns)
        self.assertIn("cm_q0_5", fm.columns)
        self.assertIn("cm_mean", fm.columns)
        self.assertIn("q_span", fm.columns)
        self.assertIn("recency", fm.columns)
        self.assertIn("hot_60", fm.columns)
        self.assertIn("dow_rate", fm.columns)
        self.assertIn("pos_tmpl", fm.columns)
        # no NaN
        self.assertFalse(fm.isnull().any().any())
        # index = numbers 1..80
        self.assertListEqual(list(fm.index), list(range(1, 81)))

    def test_position_template_count_feature(self):
        pred_long = pd.DataFrame()  # unused when templates given
        hist = _make_history_df([("2026-04-19", list(range(1, 21)))])
        templates = [
            {"source_date": "2026-04-01", "numbers": [3, 7, 11, 15, 20, 25, 30, 35, 40, 45]},
            {"source_date": "2026-04-02", "numbers": [3, 8, 12, 16, 20, 26, 31, 36, 41, 46]},
            {"source_date": "2026-04-03", "numbers": [3, 9, 13, 17, 20, 27, 32, 37, 42, 47]},
        ]
        fm = self.mod.build_feature_matrix(
            target_date="2026-04-20",
            pred_long=pred_long,
            history_df=hist,
            position_templates=templates,
        )
        self.assertEqual(fm.loc[3, "pos_tmpl"], 3)   # 3 appears in all 3 templates
        self.assertEqual(fm.loc[20, "pos_tmpl"], 3)
        self.assertEqual(fm.loc[7, "pos_tmpl"], 1)
        self.assertEqual(fm.loc[80, "pos_tmpl"], 0)


class TestFeatureNoLookahead(unittest.TestCase):
    """History features must only use draws strictly before target_date."""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_recency_gap_ignores_draws_on_or_after_target(self):
        hist = _make_history_df(
            [
                ("2026-04-19", [5] + list(range(20, 39))),  # yesterday
                ("2026-04-20", [5] + list(range(40, 59))),  # TODAY — must be ignored
            ]
        )
        gap = self.mod.recency_gap(hist, target_date="2026-04-20", max_gap=30)
        # Last valid hit for 5 is on 2026-04-19 → gap=1, NOT 0.
        self.assertEqual(gap[5], 1)

    def test_hot_window_ignores_target_day(self):
        hist = _make_history_df(
            [
                ("2026-04-19", [5] + list(range(20, 39))),
                ("2026-04-20", [5, 10] + list(range(40, 58))),  # TODAY — must be ignored
            ]
        )
        hot = self.mod.hot_window_rate(hist, target_date="2026-04-20", window=60)
        # Only 1 draw counted (2026-04-19). 5 hits once → hot_rate[5] = 1.0
        self.assertAlmostEqual(hot[5], 1.0)
        # 10 not drawn on 2026-04-19 → 0
        self.assertAlmostEqual(hot[10], 0.0)


# ─────────────────────────── scorer ───────────────────────────


class TestScorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_fit_scorer_returns_sklearn_model_with_predict_proba(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 9))
        # Create a signal in feature 0: y=1 more often when X[:,0] is large
        y = (X[:, 0] + rng.normal(scale=0.5, size=400) > 0).astype(int)
        model = self.mod.fit_scorer(X, y)
        # Should support predict_proba
        probs = model.predict_proba(X[:5])
        self.assertEqual(probs.shape, (5, 2))
        self.assertTrue(np.all(probs >= 0) and np.all(probs <= 1))

    def test_score_numbers_returns_80_floats_in_0_1(self):
        rng = np.random.default_rng(0)
        X_train = rng.normal(size=(400, 9))
        y_train = (X_train[:, 0] > 0).astype(int)
        model = self.mod.fit_scorer(X_train, y_train)
        # fake today feature matrix
        fm = pd.DataFrame(rng.normal(size=(80, 9)), index=list(range(1, 81)),
                          columns=list(self.mod.FEATURE_COLUMNS))
        scores = self.mod.score_numbers(model, fm)
        self.assertEqual(len(scores), 80)
        self.assertTrue((scores >= 0).all() and (scores <= 1).all())
        self.assertListEqual(list(scores.index), list(range(1, 81)))

    def test_calibration_curve_monotone_roughly(self):
        rng = np.random.default_rng(42)
        n = 2000
        scores = rng.uniform(size=n)
        # truths drawn s.t. P(y=1) = scores
        truths = (rng.uniform(size=n) < scores).astype(int)
        mids, rates, counts = self.mod.calibration_curve(scores, truths, n_bins=10)
        self.assertEqual(len(mids), 10)
        self.assertEqual(len(rates), 10)
        self.assertEqual(len(counts), 10)
        # high-score bin should have higher rate than low-score bin
        self.assertGreater(rates[-1], rates[0])

    def test_choose_threshold_returns_none_when_no_bin_above_floor(self):
        # All bins below 0.35 floor
        mids = np.linspace(0.05, 0.45, 10)
        rates = np.linspace(0.10, 0.30, 10)  # max 0.30 < 0.35
        counts = np.full(10, 100, dtype=int)
        tau = self.mod.choose_threshold(mids, rates, counts, precision_floor=0.35, tol_pp=3.0)
        self.assertIsNone(tau)

    def test_choose_threshold_picks_lowest_calibrated_bin_above_floor(self):
        # bins 0.10, 0.20, ..., 0.90; rates matching exactly (perfect calibration)
        mids = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
        rates = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
        counts = np.full(9, 100, dtype=int)
        tau = self.mod.choose_threshold(mids, rates, counts, precision_floor=0.35, tol_pp=3.0)
        # Lowest well-calibrated mid with rate >= 0.35 → 0.40
        self.assertAlmostEqual(tau, 0.40, places=5)

    def test_choose_threshold_rejects_overconfident_bin(self):
        # 0.40 bin is overconfident (rate 0.20 << 0.40) → rejected.
        mids = np.array([0.20, 0.40, 0.60, 0.80])
        rates = np.array([0.20, 0.20, 0.60, 0.80])  # 0.40 overconfident
        counts = np.full(4, 100, dtype=int)
        tau = self.mod.choose_threshold(mids, rates, counts, precision_floor=0.35, tol_pp=3.0)
        # 0.40 excluded (overconfident), 0.60 is the lowest qualifying
        self.assertAlmostEqual(tau, 0.60, places=5)

    def test_choose_threshold_accepts_pessimistic_bin(self):
        # 0.35 bin is *pessimistic* (emp rate 0.50 > mid 0.35). User gets bonus.
        # Should accept — asymmetric tolerance.
        mids = np.array([0.15, 0.35, 0.55])
        rates = np.array([0.15, 0.50, 0.55])
        counts = np.full(3, 100, dtype=int)
        tau = self.mod.choose_threshold(mids, rates, counts, precision_floor=0.35, tol_pp=3.0)
        self.assertAlmostEqual(tau, 0.35, places=5)

    def test_apply_threshold_empty_when_no_numbers_qualify(self):
        scores = pd.Series(0.1, index=list(range(1, 81)))
        slate = self.mod.apply_threshold(scores, tau=0.5, max_size=20)
        self.assertEqual(slate, [])

    def test_apply_threshold_small_slate(self):
        scores = pd.Series(0.1, index=list(range(1, 81)))
        scores.loc[[5, 17, 42]] = 0.6
        slate = self.mod.apply_threshold(scores, tau=0.5, max_size=20)
        self.assertEqual(sorted(slate), [5, 17, 42])

    def test_apply_threshold_caps_at_max_size(self):
        scores = pd.Series(np.linspace(0.5, 0.99, 80), index=list(range(1, 81)))
        slate = self.mod.apply_threshold(scores, tau=0.5, max_size=20)
        self.assertEqual(len(slate), 20)
        # Keeps highest-scored numbers
        self.assertIn(80, slate)  # highest score
        self.assertNotIn(1, slate)  # lowest score, cut

    def test_apply_threshold_none_tau_returns_empty(self):
        scores = pd.Series(0.99, index=list(range(1, 81)))
        slate = self.mod.apply_threshold(scores, tau=None, max_size=20)
        self.assertEqual(slate, [])


# ─────────────────────────── orchestration + CLI ───────────────────────────


class TestAssembleTrainingData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_shape_and_no_lookahead(self):
        # Fake 5 dates of predictions + truths.
        dates = ["2026-04-10", "2026-04-11", "2026-04-12", "2026-04-13", "2026-04-14"]
        truths = {d: list(range(i, i + 20)) for i, d in enumerate(dates, start=1)}
        history = _make_history_df([(d, truths[d]) for d in dates])

        # Minimal pred_long: at q=0.6, 4 specific models list [1..20]
        def loader(date_str):
            rows = []
            for m in MODELS_8[:4]:
                for n in range(1, 21):
                    rows.append({"model": m, "quantile": "0.6", "number": n})
            return pd.DataFrame(rows)

        X, y, dates_list = self.mod.assemble_training_data(
            train_dates=dates,
            pred_loader=loader,
            history_df=history,
            template_loader=lambda d: None,  # feature 9 disabled
        )
        # 5 dates × 80 numbers = 400 rows
        self.assertEqual(X.shape, (400, 9))
        self.assertEqual(y.shape, (400,))
        self.assertEqual(len(dates_list), 400)
        # Exactly 20 hits per date → 5 × 20 = 100 ones total.
        self.assertEqual(int(y.sum()), 100)

    def test_skips_dates_without_truth_or_predictions(self):
        dates = ["2026-04-10", "2026-04-11"]
        history = _make_history_df([("2026-04-10", list(range(1, 21)))])  # 04-11 missing
        def loader(d):
            rows = [{"model": MODELS_8[0], "quantile": "0.6", "number": 5}]
            return pd.DataFrame(rows)
        X, y, dates_list = self.mod.assemble_training_data(
            train_dates=dates, pred_loader=loader, history_df=history,
            template_loader=lambda d: None,
        )
        # Only 1 date survives → 80 rows
        self.assertEqual(len(X), 80)


class TestPredictSlateEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_returns_dict_with_required_keys(self):
        # Fabricate 30 days of history; number 5 is a "strong" signal (always in 6 models at q=0.6
        # AND always drawn), so the scorer should learn it.
        train_dates = [f"2026-03-{d:02d}" for d in range(1, 29)]
        rng = np.random.default_rng(0)
        history_rows = []
        for d in train_dates:
            # 5 is always drawn, rest random
            nums = [5] + list(rng.choice([n for n in range(1, 81) if n != 5], size=19, replace=False))
            history_rows.append((d, sorted(nums)))
        # Add target day without truth
        history = _make_history_df(history_rows)

        def loader(date_str):
            rows = []
            for m in MODELS_8[:6]:  # 6 models list 5 at q=0.6
                rows.append({"model": m, "quantile": "0.6", "number": 5})
            # Rest: random numbers at q=0.6
            for n in range(1, 81):
                if n == 5:
                    continue
                if rng.uniform() < 0.3:
                    rows.append({"model": MODELS_8[0], "quantile": "0.6", "number": n})
            return pd.DataFrame(rows)

        result = self.mod.predict_slate(
            target_date="2026-04-01",
            train_dates=train_dates,
            pred_loader=loader,
            history_df=history,
            template_loader=lambda d: None,
        )
        self.assertIn("slate", result)
        self.assertIn("scores", result)
        self.assertIn("tau", result)
        self.assertIn("slate_size", result)
        self.assertIn("reason", result)
        self.assertIn("disclaimer", result)
        self.assertIn("calibration", result)
        # scores is dict number→float
        self.assertEqual(len(result["scores"]), 80)
        # slate ≤ 20
        self.assertLessEqual(result["slate_size"], 20)

    def test_empty_slate_when_no_signal(self):
        # Uniform-random training with no real signal → choose_threshold returns None → empty slate.
        train_dates = [f"2026-03-{d:02d}" for d in range(1, 11)]
        rng = np.random.default_rng(0)
        history_rows = [(d, sorted(rng.choice(range(1, 81), size=20, replace=False).tolist())) for d in train_dates]
        history = _make_history_df(history_rows)
        def loader(date_str):
            rows = []
            for m in MODELS_8:
                picks = rng.choice(range(1, 81), size=10, replace=False)
                for n in picks:
                    rows.append({"model": m, "quantile": "0.6", "number": int(n)})
            return pd.DataFrame(rows)
        result = self.mod.predict_slate(
            target_date="2026-04-01",
            train_dates=train_dates,
            pred_loader=loader,
            history_df=history,
            template_loader=lambda d: None,
            precision_floor=0.99,  # impossibly high → forces empty
        )
        self.assertEqual(result["slate"], [])
        self.assertEqual(result["slate_size"], 0)
        self.assertIn("no_high_confidence", result["reason"])


class TestCLIWritesArtifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()

    def test_write_artifact_json_schema(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "meta_predictor.json"
            result = {
                "slate": [5, 17],
                "scores": {n: 0.1 for n in range(1, 81)},
                "tau": 0.4,
                "slate_size": 2,
                "window_days": 120,
                "reason": "calibrated_gated",
                "disclaimer": self.mod.CEILING_DISCLAIMER,
                "calibration": {"mids": [0.1, 0.2], "rates": [0.1, 0.22], "counts": [100, 80]},
            }
            self.mod.write_artifact(result, out_path, target_date="2026-04-20", version=self.mod.META_VERSION)
            self.assertTrue(out_path.exists())
            data = json.loads(out_path.read_text())
            self.assertEqual(data["target_date"], "2026-04-20")
            self.assertEqual(data["version"], self.mod.META_VERSION)
            self.assertIn("slate", data)
            self.assertIn("scores", data)
            self.assertIn("tau", data)
            self.assertIn("disclaimer", data)


if __name__ == "__main__":
    unittest.main()
