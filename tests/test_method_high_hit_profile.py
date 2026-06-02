"""Tests for Tools/method_high_hit_profile — the E108 high-hit / next-day / ignore augmentation.

Pure functions only; no file IO. They formalize the user's spec:
  * count how many times a method hit 45+ / 50+,
  * what those methods do on their NEXT predicted day (regression check),
  * which long-history methods are chronically low and should be ignored.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import method_high_hit_profile as hp  # noqa: E402


# history entries are (date, hits, size); size 20 -> rate = hits/20
def _hist(rates, size=20):
    return [
        (f"2026-01-{i + 1:02d}", round(r * size), size) for i, r in enumerate(rates)
    ]


class TestHighHitProfile:
    def test_counts_45_and_50(self):
        # rates: 0.50, 0.45, 0.30, 0.50, 0.20  -> n45=3 (>=0.45), n50=2 (>=0.50)
        prof = hp.high_hit_profile(_hist([0.50, 0.45, 0.30, 0.50, 0.20]))
        assert prof["n_high45"] == 3
        assert prof["n_high50"] == 2
        assert prof["n_days"] == 5

    def test_day_after_high_is_next_appearance(self):
        # high (>=0.45) days at idx 0 (0.50) and idx 3 (0.45);
        # their next-day rates are idx1=0.20 and idx4=0.10 -> mean 0.15
        prof = hp.high_hit_profile(_hist([0.50, 0.20, 0.30, 0.45, 0.10]))
        assert prof["day_after_high_n"] == 2
        assert abs(prof["day_after_high_mean"] - 0.15) < 1e-9

    def test_day_after_none_when_high_is_last(self):
        # only high day is the final entry -> no "next day" exists
        prof = hp.high_hit_profile(_hist([0.20, 0.30, 0.25, 0.50]))
        assert prof["n_high45"] == 1
        assert prof["day_after_high_n"] == 0
        assert prof["day_after_high_mean"] is None

    def test_no_high_days(self):
        prof = hp.high_hit_profile(_hist([0.20, 0.25, 0.30]))
        assert prof["n_high45"] == 0
        assert prof["n_high50"] == 0
        assert prof["day_after_high_mean"] is None


class TestIgnoreVerdict:
    def test_long_history_low_mean_is_ignored(self):
        stat = {"n_days": 40, "hit_rate": 0.228, "ci_hi": 0.244, "dead": False}
        ignore, reason = hp.ignore_verdict(stat)
        assert ignore is True
        assert "低" in reason or "low" in reason.lower()

    def test_short_history_not_ignored_even_if_low(self):
        # not enough evidence yet
        stat = {"n_days": 6, "hit_rate": 0.20, "ci_hi": 0.30, "dead": False}
        ignore, _ = hp.ignore_verdict(stat)
        assert ignore is False

    def test_ci_clearing_random_not_ignored(self):
        stat = {"n_days": 50, "hit_rate": 0.265, "ci_hi": 0.282, "dead": False}
        ignore, _ = hp.ignore_verdict(stat)
        assert ignore is False

    def test_dead_is_always_ignored(self):
        stat = {"n_days": 5, "hit_rate": 0.10, "ci_hi": 0.40, "dead": True}
        ignore, reason = hp.ignore_verdict(stat)
        assert ignore is True


class TestPooledDayAfterHigh:
    def test_pooled_aggregates_across_methods(self):
        # method A: high at idx0 -> next 0.20 ; method B: high at idx1 -> next 0.30
        a = _hist([0.50, 0.20, 0.25])
        b = _hist([0.25, 0.45, 0.30])
        mean, n = hp.pooled_day_after_high([a, b])
        assert n == 2
        assert abs(mean - 0.25) < 1e-9

    def test_pooled_empty_when_no_high(self):
        mean, n = hp.pooled_day_after_high([_hist([0.2, 0.25])])
        assert n == 0
        assert mean is None


class TestClassify:
    def test_spiky_when_high_but_regresses(self):
        prof = {"n_high45": 3, "day_after_high_mean": 0.22, "day_after_high_n": 3}
        stat = {"n_days": 13, "hit_rate": 0.27, "ci_hi": 0.36, "dead": False}
        assert hp.classify_high_hit(prof, stat) == "spiky"

    def test_ignore_label_for_chronic_low(self):
        prof = {"n_high45": 0, "day_after_high_mean": None, "day_after_high_n": 0}
        stat = {"n_days": 40, "hit_rate": 0.228, "ci_hi": 0.244, "dead": False}
        assert hp.classify_high_hit(prof, stat) == "ignore"

    def test_high_dayafter_but_unproven_ci_is_spiky_not_consistent(self):
        # day-after looks elevated but full-history CI does NOT clear random -> spiky
        prof = {"n_high45": 5, "day_after_high_mean": 0.31, "day_after_high_n": 5}
        stat = {
            "n_days": 13,
            "hit_rate": 0.24,
            "ci_lo": 0.21,
            "ci_hi": 0.36,
            "dead": False,
        }
        assert hp.classify_high_hit(prof, stat) == "spiky"

    def test_consistent_requires_proven_ci(self):
        prof = {"n_high45": 5, "day_after_high_mean": 0.31, "day_after_high_n": 5}
        stat = {
            "n_days": 60,
            "hit_rate": 0.28,
            "ci_lo": 0.255,
            "ci_hi": 0.31,
            "dead": False,
        }
        assert hp.classify_high_hit(prof, stat) == "consistent"


class TestBuildTracking:
    def test_build_tracking_block_shape(self):
        # two methods, one spiky high-hitter, one chronic-low
        histories = {
            "DensityOpt_x": _hist([0.50, 0.20, 0.45, 0.15, 0.50]),
            "AG_low": _hist([0.20] * 30),
        }
        stats = {
            "DensityOpt_x": {
                "n_days": 5,
                "hit_rate": 0.36,
                "ci_hi": 0.50,
                "ci_lo": 0.25,
                "dead": False,
                "category": "DensityOpt",
            },
            "AG_low": {
                "n_days": 30,
                "hit_rate": 0.20,
                "ci_hi": 0.235,
                "ci_lo": 0.17,
                "dead": False,
                "category": "AG",
            },
        }
        block = hp.build_high_hit_tracking(histories, stats)
        assert "pooled_day_after_high_mean" in block
        assert "high_hitters" in block and "ignore_list" in block
        names = [h["method"] for h in block["high_hitters"]]
        assert "DensityOpt_x" in names
        assert any(e["method"] == "AG_low" for e in block["ignore_list"])

    def test_render_markdown_contains_sections(self):
        block = {
            "baseline": 0.25,
            "pooled_day_after_high_mean": 0.251,
            "pooled_day_after_high_n": 120,
            "high_threshold": 0.45,
            "high_hitters": [
                {
                    "method": "DensityOpt_x",
                    "n_high45": 3,
                    "n_high50": 2,
                    "day_after_high_mean": 0.22,
                    "day_after_high_n": 3,
                    "hit_rate": 0.36,
                    "n_days": 13,
                    "label": "spiky",
                },
            ],
            "ignore_list": [
                {
                    "method": "AG_low",
                    "hit_rate": 0.20,
                    "n_days": 30,
                    "ci_hi": 0.235,
                    "reason": "长期低命中",
                },
            ],
        }
        md = hp.render_high_hit_md(block)
        assert "45+" in md or "45%" in md
        assert "次日" in md
        assert "DensityOpt_x" in md
        assert "AG_low" in md
        # honesty: must surface that the spike does not carry over
        assert "0.22" in md or "22" in md
