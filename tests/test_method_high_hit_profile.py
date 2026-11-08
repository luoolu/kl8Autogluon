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
    def test_next_draw_excludes_missing_prediction_but_crosses_market_closure(self):
        axis = ["2026-02-14", "2026-02-25", "2026-02-26", "2026-02-27"]
        history = [(axis[0], 9, 20), (axis[1], 10, 20), (axis[3], 4, 20)]
        prof = hp.high_hit_profile(history, draw_dates=axis)
        assert prof["day_after_high_n"] == 1
        assert prof["day_after_high_mean"] == 0.5
        assert hp.pooled_day_after_high([history], draw_dates=axis) == (0.5, 1)

    def test_next_draw_without_observation_is_missing_not_zero(self):
        axis = ["d1", "d2", "d3"]
        prof = hp.high_hit_profile([("d1", 9, 20), ("d3", 2, 20)], draw_dates=axis)
        assert prof["day_after_high_n"] == 0
        assert prof["day_after_high_mean"] is None

    def test_axis_excludes_future_observations_from_profile(self):
        prof = hp.high_hit_profile(
            [("d1", 9, 20), ("future", 20, 20)], draw_dates=["d1"]
        )
        assert prof["n_high45"] == 1
        assert prof["day_after_high_n"] == 0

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


# --- Windowed multi-occurrence high-hit tracking (user 2026-06-06) -------------
# Track how many times a method hit 40+/45+/50% within trailing windows of
# 1 week / 10 days / half-month / 1 month (= 7/10/15/30 draws on the issue axis),
# plus a daily-refreshed recent-form trend, with special emphasis on the
# *this-week* multi-hitters. Descriptive only (KL8 ~ i.i.d. Bernoulli 0.25).


class TestWindowedThresholdCounts:
    def test_counts_within_trailing_windows(self):
        # 12 draws; trailing 7 = idx5..11
        rates = [
            0.50,
            0.10,
            0.45,
            0.10,
            0.40,
            0.10,  # idx0..5
            0.50,
            0.10,
            0.45,
            0.10,
            0.40,
            0.10,  # idx6..11
        ]
        out = hp.windowed_threshold_counts(_hist(rates))
        w7 = out["近1周"]
        assert w7["n"] == 7  # last 7 draws: idx5..11
        # idx5..11 = [0.10,0.50,0.10,0.45,0.10,0.40,0.10]
        assert w7["counts"]["50+"] == 1
        assert w7["counts"]["45+"] == 2  # 0.50, 0.45
        assert w7["counts"]["40+"] == 3  # 0.50, 0.45, 0.40
        wM = out["近1月"]
        assert wM["n"] == 12  # only 12 draws of history
        assert wM["counts"]["50+"] == 2
        assert wM["counts"]["45+"] == 4
        assert wM["counts"]["40+"] == 6

    def test_thresholds_are_nested_per_window(self):
        out = hp.windowed_threshold_counts(_hist([0.5, 0.45, 0.4, 0.3, 0.6]))
        for w in out.values():
            c = w["counts"]
            assert c["40+"] >= c["45+"] >= c["50+"]

    def test_short_history_window_n_is_len(self):
        out = hp.windowed_threshold_counts(_hist([0.5, 0.4, 0.3]))
        assert out["近1月"]["n"] == 3
        assert out["近1周"]["n"] == 3

    def test_empty_history_safe(self):
        out = hp.windowed_threshold_counts([])
        assert out["近1周"]["n"] == 0
        assert out["近1周"]["counts"]["40+"] == 0
        assert out["近1周"]["mean_rate"] == 0.0


class TestWindowedHitTrend:
    def test_rising_when_recent_hotter(self):
        rates = [0.20] * 23 + [0.50] * 7
        t = hp.windowed_hit_trend(_hist(rates))
        assert t["rate_short"] > t["rate_long"]
        assert t["direction"] == "📈"

    def test_falling_when_recent_colder(self):
        rates = [0.50] * 23 + [0.10] * 7
        t = hp.windowed_hit_trend(_hist(rates))
        assert t["direction"] == "📉"

    def test_flat_when_steady(self):
        t = hp.windowed_hit_trend(_hist([0.25] * 30))
        assert t["direction"] == "→"
        assert abs(t["delta"]) < 0.03

    def test_empty_safe(self):
        t = hp.windowed_hit_trend([])
        assert t["direction"] == "→"
        assert t["rate_short"] == 0.0 and t["rate_long"] == 0.0

    def test_deterministic(self):
        h = _hist([0.3, 0.5, 0.2, 0.4, 0.6, 0.1, 0.5, 0.3, 0.4])
        assert hp.windowed_hit_trend(h) == hp.windowed_hit_trend(h)


class TestBuildWindowedHighHit:
    def test_global_draw_windows_do_not_backfill_missing_predictions(self):
        axis = [f"d{i:02}" for i in range(1, 11)]
        history = [("d01", 10, 20), ("d02", 9, 20), ("d10", 4, 20)]
        block = hp.build_windowed_high_hit_tracking(
            {"A": history}, {"A": self._stat()}, draw_dates=axis
        )
        entry = block["tracked"][0]
        week = entry["windows"]["近1周"]
        assert week["counts"] == {"50+": 0, "45+": 0, "40+": 0}
        assert week["n"] == 1
        assert week["expected_n"] == 7
        assert week["missing_n"] == 6
        assert week["coverage"] == 0.1429
        assert week["mean_rate"] == 0.2
        assert entry["trend"]["rate_short"] == 0.2
        assert block["weekly_high_hitters"] == []

    def test_market_closed_days_do_not_consume_window_slots(self):
        axis = ["2026-02-14", "2026-02-25", "2026-02-26"]
        history = [(axis[0], 10, 20), (axis[1], 9, 20), (axis[2], 4, 20)]
        window = hp.windowed_threshold_counts(
            history, windows=(("two", 2),), draw_dates=axis
        )["two"]
        assert window["counts"] == {"50+": 0, "45+": 1, "40+": 1}
        assert window["n"] == window["expected_n"] == 2
        assert window["coverage"] == 1.0

    def test_missing_whole_window_keeps_mean_missing(self):
        axis = [f"d{i:02}" for i in range(1, 11)]
        window = hp.windowed_threshold_counts([("d01", 10, 20)], draw_dates=axis)
        assert window["近1周"]["n"] == 0
        assert window["近1周"]["mean_rate"] is None
        trend = hp.windowed_hit_trend([("d01", 10, 20)], draw_dates=axis)
        assert trend["rate_short"] is None
        assert trend["delta"] is None

    def _stat(self, **kw):
        base = {
            "n_days": 30,
            "hit_rate": 0.26,
            "ci_hi": 0.33,
            "ci_lo": 0.24,
            "dead": False,
            "category": "LSTM",
        }
        base.update(kw)
        return base

    def _histories(self):
        return {
            # 2+ x40+ inside last 7 draws -> tracked AND weekly
            "LSTM_hot": _hist([0.2] * 10 + [0.45, 0.2, 0.5, 0.2, 0.4, 0.2, 0.2]),
            # 3 spikes but all >7 draws ago -> tracked (month) but NOT weekly
            "LSTM_old": _hist([0.5, 0.45, 0.4] + [0.2] * 20),
            # never high -> excluded
            "LSTM_cold": _hist([0.2] * 23),
        }

    def test_selects_multi_occurrence_and_weekly(self):
        h = self._histories()
        stats = {m: self._stat() for m in h}
        block = hp.build_windowed_high_hit_tracking(h, stats, min_occurrences=2)
        tracked = {t["method"] for t in block["tracked"]}
        assert "LSTM_hot" in tracked and "LSTM_old" in tracked
        assert "LSTM_cold" not in tracked
        weekly = {w["method"] for w in block["weekly_high_hitters"]}
        assert "LSTM_hot" in weekly  # recent spikes -> weekly reminder
        assert "LSTM_old" not in weekly  # spikes are stale (>7 draws ago)

    def test_tracked_entry_has_windows_trend_label(self):
        h = self._histories()
        stats = {m: self._stat() for m in h}
        block = hp.build_windowed_high_hit_tracking(h, stats)
        e = next(t for t in block["tracked"] if t["method"] == "LSTM_hot")
        assert "近1周" in e["windows"] and "近1月" in e["windows"]
        assert e["trend"]["direction"] in ("📈", "📉", "→")
        assert "label" in e

    def test_dead_methods_excluded(self):
        h = {"X_dead": _hist([0.5, 0.45, 0.4] + [0.2] * 5)}
        stats = {"X_dead": self._stat(dead=True)}
        block = hp.build_windowed_high_hit_tracking(h, stats)
        assert block["tracked"] == []
        assert block["weekly_high_hitters"] == []

    def test_caps_lists_but_reports_totals(self):
        h = {
            "LSTM_a": _hist([0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2]),
            "LSTM_b": _hist([0.45, 0.45, 0.2, 0.2, 0.2, 0.2, 0.2]),
        }
        stats = {m: self._stat() for m in h}
        block = hp.build_windowed_high_hit_tracking(h, stats, max_tracked=1)
        assert block["n_tracked"] == 2  # total qualifying
        assert len(block["tracked"]) == 1  # capped for publish size
        # severity sort: the 50+ method ranks first
        assert block["tracked"][0]["method"] == "LSTM_a"

    def test_pooled_headline_present(self):
        h = self._histories()
        stats = {m: self._stat() for m in h}
        block = hp.build_windowed_high_hit_tracking(h, stats)
        assert "pooled_day_after_high_mean" in block
        assert "windows" in block and "thresholds" in block


class TestWeeklyReminderAlert:
    def test_none_when_empty(self):
        assert hp.weekly_reminder_alert({"weekly_high_hitters": []}) is None

    def test_builds_alert_with_trend(self):
        block = {
            "n_weekly": 1,
            "min_occurrences": 2,
            "weekly_high_hitters": [
                {
                    "method": "LSTM_hot",
                    "category": "LSTM",
                    "counts_7d": {"50+": 1, "45+": 2, "40+": 3},
                    "trend": {"direction": "📈"},
                }
            ],
        }
        a = hp.weekly_reminder_alert(block)
        assert a["type"] == "WEEKLY_HIGH_HIT"
        assert any("LSTM_hot" in m for m in a["methods"])
        assert "近7天" in a["message"] or "本周" in a["message"]


class TestRenderWindowedHighHit:
    def _block(self):
        win = {
            "n": 7,
            "mean_rate": 0.30,
            "counts": {"50+": 1, "45+": 2, "40+": 3},
        }
        return {
            "windows": [
                {"label": "近1周", "n": 7},
                {"label": "近10天", "n": 10},
                {"label": "近半月", "n": 15},
                {"label": "近1月", "n": 30},
            ],
            "thresholds": [
                {"label": "50+", "value": 0.5},
                {"label": "45+", "value": 0.45},
                {"label": "40+", "value": 0.4},
            ],
            "min_occurrences": 2,
            "pooled_day_after_high_mean": 0.248,
            "pooled_day_after_high_n": 300,
            "n_tracked": 1,
            "n_weekly": 1,
            "weekly_high_hitters": [
                {
                    "method": "LSTM_hot",
                    "category": "LSTM",
                    "counts_7d": {"50+": 1, "45+": 2, "40+": 3},
                    "trend": {
                        "direction": "📈",
                        "rate_short": 0.40,
                        "rate_long": 0.27,
                        "delta": 0.13,
                    },
                }
            ],
            "tracked": [
                {
                    "method": "LSTM_hot",
                    "category": "LSTM",
                    "hit_rate": 0.29,
                    "ci_lo": 0.25,
                    "n_days": 17,
                    "label": "spiky",
                    "windows": {
                        "近1周": dict(win),
                        "近10天": dict(win),
                        "近半月": dict(win),
                        "近1月": dict(win),
                    },
                    "trend": {
                        "direction": "📈",
                        "rate_short": 0.40,
                        "rate_long": 0.27,
                        "delta": 0.13,
                    },
                }
            ],
        }

    def test_render_contains_windows_thresholds_and_method(self):
        md = hp.render_windowed_high_hit_md(self._block())
        assert "近1周" in md and "近1月" in md
        assert "40+" in md and "50+" in md
        assert "LSTM_hot" in md
        assert "趋势" in md

    def test_render_has_weekly_reminder_and_honesty(self):
        md = hp.render_windowed_high_hit_md(self._block())
        # the user's emphasis: a this-week reminder callout
        assert "本周" in md or "近7天" in md
        # honesty: descriptive, not predictive (day-after ~25%)
        assert "25" in md or "不预测" in md or "描述" in md

    def test_render_empty_block_safe(self):
        md = hp.render_windowed_high_hit_md(
            {
                "windows": [{"label": "近1周", "n": 7}],
                "thresholds": [{"label": "40+", "value": 0.4}],
                "tracked": [],
                "weekly_high_hitters": [],
                "n_tracked": 0,
                "n_weekly": 0,
                "pooled_day_after_high_mean": None,
                "pooled_day_after_high_n": 0,
                "min_occurrences": 2,
            }
        )
        assert isinstance(md, str) and "高命中" in md


class TestSizeAwareNull:
    """E153: one rate bar is 10-100x harder for big pools (P(>=45%): size 20 2.1%,
    size 35 0.02%), so raw counts rank pools by size. Each window now carries the
    random-pool expectation for the pool sizes it actually saw, and the tracked
    list is ordered by the excess over that expectation."""

    def test_null_tail_prob_matches_exact_hypergeometric(self):
        assert abs(hp.null_tail_prob(20, 0.45) - 0.021024) < 1e-5  # P(X>=9)
        assert abs(hp.null_tail_prob(20, 0.50) - 0.004743) < 1e-5  # P(X>=10)
        assert abs(hp.null_tail_prob(35, 0.45) - 0.000191) < 1e-5  # P(X>=16)
        assert hp.null_tail_prob(0, 0.45) == 0.0

    def test_window_reports_null_expected_counts_by_actual_sizes(self):
        hist = [("d1", 9, 20), ("d2", 3, 20), ("d3", 16, 35)]
        w = hp.windowed_threshold_counts(hist, windows=(("all", 3),))["all"]
        exp45 = 2 * hp.null_tail_prob(20, 0.45) + hp.null_tail_prob(35, 0.45)
        assert abs(w["null_expected"]["45+"] - round(exp45, 4)) < 1e-9
        assert w["counts"]["45+"] == 2

    def test_tracked_sorted_by_excess_over_size_matched_null(self):
        big = [(f"2026-01-{i + 1:02d}", 2, 35) for i in range(28)] + [
            ("2026-01-29", 14, 35),
            ("2026-01-30", 14, 35),
        ]  # 2x40%+ at size 35: expected ~0.21
        small = _hist([0.2] * 28 + [0.4, 0.4])  # 2x40%+ at size 20: expected ~2.1
        stat = {"n_days": 30, "hit_rate": 0.25, "ci_lo": 0.2, "dead": False}
        block = hp.build_windowed_high_hit_tracking(
            {"small": small, "big": big}, {"small": stat, "big": stat}
        )
        assert [e["method"] for e in block["tracked"]] == ["big", "small"]
        md = hp.render_windowed_high_hit_md(block)
        assert "随机期望" in md
