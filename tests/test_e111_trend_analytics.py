"""Contract tests for the E111 dynamic-tracking analytics
(Tools/method_trend_analytics.py).

E111 extends the E110 trend report with three *descriptive* analytics the user
asked for in plain language:

  1. persistence_profile  — "how many days does a method stay hot before it falls
     back?"  (run-length / autocorrelation / day-after-high mean reversion)
  2. complementary_pairs  — "which two methods are most complementary (smallest
     overlap, biggest combined coverage)?"  (forward-looking, today's pools)
  3. cohit_pairs          — "which two methods both hit 10/20 on the same day?"
     (retrospective same-day co-hit counting + day clustering)

These tests lock the honest math (i.i.d. run-length baseline, size-law union
expectation, hypergeometric co-hit baseline), determinism, and no-leakage, so
the daily report never overclaims an edge that E104-E110 proved absent.

Run: .venv/bin/pytest tests/test_e111_trend_analytics.py -q
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import method_trend_analytics as A  # noqa: E402
import method_trend_picker as T  # noqa: E402


# --------------------------------------------------------------------------
# Synthetic panel helpers (deterministic, no draw files needed)
# --------------------------------------------------------------------------
def _panel_from_rates(method_rates: dict[str, list[int]]):
    """Build (dates, per_day) from {method: [hits_per_day]} (all size-20).

    Every method shares the same number of days; pools are irrelevant for the
    persistence/co-hit math (only hits/size are used) so we stub them as the
    first ``hits`` integers, which keeps ``hits == len(pool & draw)`` honest
    enough for the analytics under test.
    """
    n = max(len(v) for v in method_rates.values())
    dates = [f"2026-01-{i + 1:02d}" for i in range(n)]
    per_day: dict[str, dict[str, tuple[set[int], int, int]]] = {d: {} for d in dates}
    for m, hits in method_rates.items():
        for j, h in enumerate(hits):
            per_day[dates[j]][m] = (set(range(1, h + 1)), h, 20)
    return dates, per_day


# --------------------------------------------------------------------------
# 1. persistence_profile — run length / autocorr / mean reversion
# --------------------------------------------------------------------------
def test_persistence_pooled_run_length_matches_iid_baseline():
    """A method whose hits are pure i.i.d. coin-flips must show a pooled hot-run
    mean close to the analytic 1/(1-p) and a near-zero lag-1 autocorrelation."""
    import numpy as np

    rng = np.random.default_rng(7)
    # 30 methods x 120 days of i.i.d. Hypergeometric(80,20,20) hits
    rates = {}
    for i in range(30):
        draws = rng.hypergeometric(20, 60, 20, size=120)
        rates[f"m{i}"] = list(int(x) for x in draws)
    dates, per_day = _panel_from_rates(rates)
    prof = A.persistence_profile(per_day, dates, hot_threshold=0.30, min_history=20)
    pooled = prof["pooled"]
    # observed mean run length should land near the i.i.d. expectation 1/(1-p)
    assert pooled["iid_run_mean"] > 1.0
    assert abs(pooled["run_mean"] - pooled["iid_run_mean"]) < 0.5
    # white noise -> |autocorr| small
    assert abs(pooled["lag1_autocorr"]) < 0.15
    # day-after-high regresses to ~baseline (no momentum)
    assert abs(pooled["day_after_high_rate"] - 0.25) < 0.08


def test_persistence_detects_a_real_streak():
    """A planted 5-day hot streak must be reflected in longest_run/current_streak."""
    rates = {
        # 10 quiet days (rate 0.10) then 5 hot days (rate 0.50) at the very end
        "streaky": [2] * 10 + [10] * 5,
        "flat": [5] * 15,
    }
    dates, per_day = _panel_from_rates(rates)
    prof = A.persistence_profile(per_day, dates, hot_threshold=0.30, min_history=5)
    by = {r["method"]: r for r in prof["per_method"]}
    assert by["streaky"]["longest_run"] == 5
    assert by["streaky"]["current_streak"] == 5  # streak runs to the most recent day
    assert by["flat"]["longest_run"] == 0  # 0.25 < 0.30 -> never "hot"
    assert by["flat"]["current_streak"] == 0


def test_persistence_per_method_sorted_and_bounded():
    rates = {f"m{i}": [i % 11] * 30 for i in range(8)}
    dates, per_day = _panel_from_rates(rates)
    prof = A.persistence_profile(per_day, dates, min_history=10)
    pm = prof["per_method"]
    # sorted by current_streak desc then longest_run desc (deterministic)
    keys = [(r["current_streak"], r["longest_run"]) for r in pm]
    assert keys == sorted(keys, reverse=True)
    for r in pm:
        assert 0 <= r["current_streak"] <= r["n_days"]
        assert 0 <= r["longest_run"] <= r["n_days"]


def test_persistence_is_deterministic():
    rates = {f"m{i}": [(i + j) % 9 for j in range(40)] for i in range(6)}
    dates, per_day = _panel_from_rates(rates)
    a = A.persistence_profile(per_day, dates)
    b = A.persistence_profile(per_day, dates)
    assert a == b


# --------------------------------------------------------------------------
# 2. complementary_pairs — forward-looking coverage (today's pools)
# --------------------------------------------------------------------------
def test_complementary_pairs_ranks_disjoint_first():
    pools = {
        "a": set(range(1, 21)),
        "b": set(range(21, 41)),  # disjoint from a -> Jaccard 0, union 40
        "c": set(range(1, 21)),  # identical to a -> Jaccard 1
        "d": set(range(11, 31)),  # half overlap with a
    }
    res = A.complementary_pairs(pools, ["a", "b", "c", "d"], top_n=3)
    comp = res["complementary"]
    # the most complementary pair must be the disjoint one
    top = comp[0]
    assert {top["method_a"], top["method_b"]} == {"a", "b"}
    assert top["jaccard"] == pytest.approx(0.0)
    assert top["union_size"] == 40
    # honest size-law expectation on the union
    assert top["expected_union_hits"] == pytest.approx(0.25 * 40)
    # the identical pair (a,c) is an alias group, not an independent pair
    red = {(p["method_a"], p["method_b"]) for p in res["redundant"]}
    assert ("a", "c") not in red and ("c", "a") not in red
    assert res["duplicate_groups"] == [
        {"canonical": "a", "aliases": ["a", "c"], "size": 20}
    ]


def test_complementary_pairs_jaccard_sorted_and_valid():
    pools = {m: set(range(i, i + 20)) for i, m in enumerate(["a", "b", "c", "d", "e"])}
    res = A.complementary_pairs(pools, list(pools), top_n=4, candidate_n=5)
    js = [p["jaccard"] for p in res["complementary"]]
    assert js == sorted(js)  # ascending Jaccard = most complementary first
    for p in res["complementary"]:
        assert 0.0 <= p["jaccard"] <= 1.0
        assert p["union_size"] == len(pools[p["method_a"]] | pools[p["method_b"]])
        assert p["overlap"] == len(pools[p["method_a"]] & pools[p["method_b"]])


def test_complementary_pairs_empty():
    res = A.complementary_pairs({}, [], top_n=3)
    assert res["complementary"] == [] and res["redundant"] == []


def test_complementary_pairs_collapses_identical_today_pools():
    """Exact duplicate pools are aliases of one signal, not independent methods.

    This protects q0.5/qmean rows that produce byte-identical top-20 pools from
    being promoted as an "互补" pair or a redundant pair in the daily report.
    """
    base = set(range(1, 21))
    pools = {
        "AG_TemporalFusionTransformer_q0.5": base,
        "AG_TemporalFusionTransformer_qmean": set(base),
        "other": set(range(21, 41)),
        "semi": set(range(11, 31)),
    }
    res = A.complementary_pairs(
        pools,
        [
            "AG_TemporalFusionTransformer_q0.5",
            "AG_TemporalFusionTransformer_qmean",
            "other",
            "semi",
        ],
        top_n=5,
    )

    forbidden = {"AG_TemporalFusionTransformer_q0.5", "AG_TemporalFusionTransformer_qmean"}
    for bucket in ("complementary", "redundant"):
        assert all(
            {p["method_a"], p["method_b"]} != forbidden for p in res[bucket]
        )
    assert res["candidate_n"] == 3
    assert res["duplicate_groups"] == [
        {
            "canonical": "AG_TemporalFusionTransformer_q0.5",
            "aliases": [
                "AG_TemporalFusionTransformer_q0.5",
                "AG_TemporalFusionTransformer_qmean",
            ],
            "size": 20,
        }
    ]


# --------------------------------------------------------------------------
# 3. cohit_pairs — retrospective same-day co-hit (>=10/20)
# --------------------------------------------------------------------------
def test_cohit_pairs_counts_same_day_double_highs():
    # a & b both hit >=10 on days 0 and 1; c never does
    rates = {
        "a": [12, 11] + [3] * 8,
        "b": [10, 13] + [4] * 8,
        "c": [2] * 10,
    }
    dates, per_day = _panel_from_rates(rates)
    res = A.cohit_pairs(per_day, dates, threshold=10, min_history=5, top_n=5)
    pairs = {(p["method_a"], p["method_b"]): p for p in res["pairs"]}
    ab = pairs.get(("a", "b")) or pairs.get(("b", "a"))
    assert ab is not None and ab["co_days"] == 2
    # pooled clustering: 2 days had >=1 winner; max winners on a day == 2
    assert res["pooled"]["days_any_ge"] == 2
    assert res["pooled"]["max_winners_one_day"] == 2
    # the honest i.i.d. co-hit baseline is p^2 (independence), tiny but present
    assert 0.0 < res["pooled"]["iid_cell_rate"] < 0.02


def test_cohit_pairs_collapses_identical_method_pools_before_pairing():
    """Same-day co-hit pairs must not count q0.5/qmean duplicates as a pair."""
    rates = {
        "AG_TemporalFusionTransformer_q0.5": [12, 11] + [3] * 8,
        "AG_TemporalFusionTransformer_qmean": [12, 11] + [3] * 8,
        "other": [10, 13] + [4] * 8,
    }
    dates, per_day = _panel_from_rates(rates)
    res = A.cohit_pairs(per_day, dates, threshold=10, min_history=5, top_n=5)
    pairs = {(p["method_a"], p["method_b"]): p for p in res["pairs"]}

    assert (
        "AG_TemporalFusionTransformer_q0.5",
        "AG_TemporalFusionTransformer_qmean",
    ) not in pairs
    assert (
        "AG_TemporalFusionTransformer_qmean",
        "AG_TemporalFusionTransformer_q0.5",
    ) not in pairs
    co = pairs.get(("AG_TemporalFusionTransformer_q0.5", "other"))
    assert co is not None and co["co_days"] == 2
    assert res["pooled"]["n_methods"] == 2


def test_cohit_pairs_observed_clusters_above_independence_note():
    """co-hits cluster on shared 'alignable' draws; observed cell-rate is
    reported alongside the i.i.d. cell-rate so the report can show it's a
    day-effect, not a per-pair skill."""
    rates = {
        "a": [11, 11, 11] + [5] * 7,
        "b": [11, 11, 11] + [5] * 7,
    }
    dates, per_day = _panel_from_rates(rates)
    res = A.cohit_pairs(per_day, dates, threshold=10, min_history=5)
    assert 0.0 <= res["pooled"]["per_cell_rate"] <= 1.0
    assert res["pooled"]["iid_cell_rate"] == pytest.approx(T.hyper_tail(10, 20) ** 2)


def test_cohit_pairs_empty_when_no_double_highs():
    rates = {"a": [5] * 20, "b": [6] * 20}
    dates, per_day = _panel_from_rates(rates)
    res = A.cohit_pairs(per_day, dates, threshold=10, min_history=5)
    assert res["pairs"] == []
    assert res["pooled"]["days_any_ge"] == 0


def test_cohit_pairs_deterministic():
    rates = {"a": [10, 11, 3, 12], "b": [11, 10, 4, 13], "c": [12, 2, 5, 11]}
    dates, per_day = _panel_from_rates(rates)
    assert A.cohit_pairs(per_day, dates, threshold=10, min_history=2) == A.cohit_pairs(
        per_day, dates, threshold=10, min_history=2
    )


# --------------------------------------------------------------------------
# Render helpers — markdown smoke (honest framing present, no edge claims)
# --------------------------------------------------------------------------
def test_render_helpers_return_markdown_lines():
    rates = {
        "a": [10, 11, 3, 12, 4, 5, 6, 7, 8, 2, 9, 10],
        "b": [11, 10, 4, 13, 5, 6, 3, 8, 7, 4, 6, 11],
    }
    dates, per_day = _panel_from_rates(rates)
    prof = A.persistence_profile(per_day, dates, min_history=5)
    co = A.cohit_pairs(per_day, dates, threshold=10, min_history=5)
    comp = A.complementary_pairs(
        {"a": set(range(1, 21)), "b": set(range(21, 41))}, ["a", "b"]
    )
    for render, block in (
        (A.render_persistence, prof),
        (A.render_cohit, co),
        (A.render_complementary, comp),
    ):
        lines = render(block)
        assert isinstance(lines, list) and all(isinstance(x, str) for x in lines)
        assert any(s.strip() for s in lines)


def test_short_name_preserves_distinguishing_suffix():
    labels = [
        "AG_ChronosWithRegressor[bolt_small]_q0.5",
        "AG_ChronosWithRegressor[bolt_small]_q0.9",
    ]
    shortened = [A._short(label, 34) for label in labels]
    assert len(set(shortened)) == len(labels)
    assert all(len(label) <= 34 for label in shortened)
    assert shortened[0].endswith("q0.5")
    assert shortened[1].endswith("q0.9")


# --------------------------------------------------------------------------
# No-leakage on the real panel (history strictly before target)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def panel():
    return T.load_panel()


def test_analytics_no_leakage_use_history_only(panel):
    dates, per_day, _draws = panel
    target = dates[-1]
    history = [d for d in dates if d < target]
    assert target not in history
    prof = A.persistence_profile(per_day, history)
    co = A.cohit_pairs(per_day, history)
    # the target date must not appear in any history-derived computation
    assert prof["pooled"]["n_methods"] > 0
    assert co["pooled"]["n_days"] == len(history)


def test_persistence_real_panel_confirms_no_cycle(panel):
    """On the real 140+ day panel the pooled hot-run mean must hug the i.i.d.
    baseline and autocorrelation must be ~0 — the data-backed 'no cycle' claim
    the report makes to the user."""
    dates, per_day, _draws = panel
    prof = A.persistence_profile(per_day, dates, hot_threshold=0.30, min_history=60)
    pooled = prof["pooled"]
    assert abs(pooled["run_mean"] - pooled["iid_run_mean"]) < 0.6
    assert abs(pooled["lag1_autocorr"]) < 0.1
    assert abs(pooled["day_after_high_rate"] - 0.25) < 0.05
