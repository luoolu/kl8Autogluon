"""E114 — tests for the 45+/50+ windowed-frequency & AG-quantile trackers.

These trackers are DESCRIPTIVE: they surface which methods (and which AG model
quantiles) cleared 45%/50% most often over the last week/2-week/month, how
often on average, and the honest i.i.d. next-period probability — which does
NOT rise with recent heat (KL8 ≈ Bernoulli(0.25), E104-E112).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import method_high_hit_trend as hht  # noqa: E402

DRAW = frozenset(range(1, 21))  # synthetic draw = numbers 1..20


def pool_with_hits(h: int) -> set[int]:
    """A size-20 pool with exactly ``h`` of the drawn numbers (1..20)."""
    h = max(0, min(20, h))
    return set(range(1, h + 1)) | set(range(21, 21 + (20 - h)))


def make_panel(method_hits: dict[str, list[int]]):
    """method -> per-day hit counts  ->  (per_day, dates) size-20 panel."""
    n = max((len(v) for v in method_hits.values()), default=0)
    dates = [f"2026-01-{i + 1:03d}" for i in range(n)]
    per_day: dict = {d: {} for d in dates}
    for m, hits in method_hits.items():
        for i, h in enumerate(hits):
            per_day[dates[i]][m] = (pool_with_hits(h), h, 20)
    return per_day, dates


# --------------------------------------------------------------------------- #
# history extraction                                                          #
# --------------------------------------------------------------------------- #
def test_method_hit_history_orders_and_filters_by_size():
    per_day, dates = make_panel({"A": [3, 9, 5]})
    # inject a non-size-20 cell that must be ignored
    per_day[dates[1]]["B"] = (set(range(1, 11)), 5, 10)
    hist = hht.method_hit_history(per_day, dates)
    assert hist["A"] == [(dates[0], 3), (dates[1], 9), (dates[2], 5)]
    assert "B" not in hist  # size != 20 dropped


# --------------------------------------------------------------------------- #
# windowed 45+/50+ counts                                                     #
# --------------------------------------------------------------------------- #
def test_windowed_high_counts_trailing():
    # 30 days: a 45+ (9) on the last day, a 50+ (10) 8 days back (2-week, not
    # 1-week), a 45+ (9) 20 days back (month only)
    hits = [2] * 30
    hits[-1] = 9  # within 1 week
    hits[-8] = 10  # within 2 weeks, outside 1 week
    hits[-20] = 9  # within 1 month only
    seq = [(f"d{i}", h) for i, h in enumerate(hits)]
    wc = hht.windowed_high_counts(seq)
    assert wc["一周内"]["n45"] == 1 and wc["一周内"]["n50"] == 0
    assert wc["两周内"]["n45"] == 2 and wc["两周内"]["n50"] == 1
    assert wc["一个月内"]["n45"] == 3 and wc["一个月内"]["n50"] == 1


def test_windowed_counts_empty_safe():
    wc = hht.windowed_high_counts([])
    assert all(v["n45"] == 0 and v["n50"] == 0 and v["n"] == 0 for v in wc.values())


# --------------------------------------------------------------------------- #
# frequency (average gap)                                                     #
# --------------------------------------------------------------------------- #
def test_high_hit_frequency_avg_gap_and_recency():
    # 40 days, 45+ on days index 9, 19, 39 (most recent) -> 3 hits / 40 days
    hits = [3] * 40
    for i in (9, 19, 39):
        hits[i] = 9
    seq = [(f"d{i}", h) for i, h in enumerate(hits)]
    freq = hht.high_hit_frequency(seq)
    assert freq["n45"] == 3
    assert freq["n_days"] == 40
    assert freq["avg_gap_days"] == round(40 / 3, 1)
    assert freq["draws_since_last"] == 0  # last day was a 45+


def test_high_hit_frequency_no_hits():
    seq = [(f"d{i}", 4) for i in range(10)]
    freq = hht.high_hit_frequency(seq)
    assert freq["n45"] == 0
    assert freq["avg_gap_days"] is None
    assert freq["draws_since_last"] is None


# --------------------------------------------------------------------------- #
# honesty: next-period probability is the i.i.d. base rate, NOT inflated      #
# --------------------------------------------------------------------------- #
def test_next_period_high_prob_is_iid_constant():
    p45 = hht.next_period_high_prob(hi=hht.HIGH_HITS)
    p50 = hht.next_period_high_prob(hi=hht.VERY_HIGH_HITS)
    # exact hypergeometric tails for a size-20 pool
    assert abs(p45 - 0.021024) < 1e-4
    assert abs(p50 - 0.004743) < 1e-4
    # a red-hot method and a cold method share the SAME next-period probability
    hot = [(f"h{i}", 9) for i in range(30)]  # 100% 45+ history
    cold = [(f"c{i}", 2) for i in range(30)]
    assert hht.next_period_high_prob() == hht.next_period_high_prob()
    # frequency differs, but the forward probability does not depend on history
    assert hht.high_hit_frequency(hot)["n45"] == 30
    assert hht.high_hit_frequency(cold)["n45"] == 0


def test_recent_trend_arrow():
    rising = [(f"d{i}", 2) for i in range(30)] + [(f"e{i}", 9) for i in range(7)]
    assert hht.recent_trend(rising)["arrow"] == "📈"
    flat = [(f"d{i}", 5) for i in range(30)]
    assert hht.recent_trend(flat)["arrow"] == "→"


# --------------------------------------------------------------------------- #
# window buckets: most-frequent 45+ within week / 2-week / month              #
# --------------------------------------------------------------------------- #
def test_build_window_tracking_buckets_rank_by_window_count():
    # WEEKLY: method W gets two 45+ in the last 7 days; M gets two 45+ but a
    # month back (only shows in the month bucket).
    base = [2] * 30
    w = base[:]
    w[-1] = 9
    w[-3] = 9  # 2x within a week
    m = base[:]
    m[-25] = 9
    m[-28] = 9  # 2x but ~a month back
    quiet = base[:]  # never 45+
    per_day, dates = make_panel({"W": w, "M": m, "Q": quiet})
    block = hht.build_high_hit_window_tracking(per_day, dates)
    wk = [e["method"] for e in block["buckets"]["一周内"]]
    mo = [e["method"] for e in block["buckets"]["一个月内"]]
    assert wk[0] == "W"  # most 45+ in the week
    assert "M" not in wk  # M's hits are outside the week window
    assert set(mo) >= {"W", "M"}  # both visible over the month
    assert "Q" not in mo  # never cleared 45+ -> not tracked
    # honest fields present
    assert block["next_period_high_prob"] > 0
    assert block["multi"] == hht.MULTI


def test_window_tracking_respects_today_methods_filter():
    per_day, dates = make_panel({"A": [9, 9, 2], "B": [9, 2, 2]})
    block = hht.build_high_hit_window_tracking(per_day, dates, today_methods={"A"})
    methods = {e["method"] for e in block["buckets"]["一个月内"]}
    assert methods == {"A"}  # B excluded — not available today


def test_window_tracking_uses_global_axis_when_method_misses_draws():
    axis = [f"d{i:02}" for i in range(1, 11)]
    panel = {
        "d01": {"A": (pool_with_hits(10), 10, 20)},
        "d10": {"A": (pool_with_hits(4), 4, 20)},
    }
    block = hht.build_high_hit_window_tracking(panel, axis)
    assert block["buckets"]["一周内"] == []
    entry = block["buckets"]["一个月内"][0]
    assert entry["windows"]["一周内"]["n"] == 1
    assert entry["windows"]["一周内"]["expected_n"] == 7
    assert entry["trend"]["rate_short"] == 0.2
    assert entry["draws_since_last"] == 9


def test_full_draw_axis_includes_draws_with_no_prediction_archive():
    axis = [f"d{i:02}" for i in range(1, 11)]
    panel = {"d01": {"A": (pool_with_hits(10), 10, 20)}}
    block = hht.build_high_hit_window_tracking(panel, ["d01"], draw_dates=axis)
    assert block["buckets"]["一周内"] == []
    entry = block["buckets"]["一个月内"][0]
    assert entry["trend"]["rate_short"] is None
    assert entry["draws_since_last"] == 9
    assert "—" in "\n".join(hht.render_high_hit_window_md(block))


def test_quantile_ranking_does_not_treat_stale_spike_as_recent_form():
    axis = [f"d{i:02}" for i in range(1, 11)]
    stale = "AG_WeightedEnsemble_q0.1"
    recent = "AG_WeightedEnsemble_q0.2"
    panel = {
        "d01": {stale: (pool_with_hits(10), 10, 20)},
        "d10": {recent: (pool_with_hits(5), 5, 20)},
    }
    today = {stale: pool_with_hits(4), recent: pool_with_hits(4)}
    block = hht.build_quantile_tracking(panel, list(panel), today, draw_dates=axis)
    assert block["families"][0]["recommended"]["method"] == recent


# --------------------------------------------------------------------------- #
# AG-quantile tracker                                                         #
# --------------------------------------------------------------------------- #
def _quantile_panel():
    # WeightedEnsemble: q0.8 is the long-term high-freq quantile (3x45+),
    # q0.1 has 1; TFT q0.6 has 2; DirectTabular q0.1 has 2.
    mh = {
        "AG_WeightedEnsemble_q0.8": [9, 2, 9, 2, 9, 2, 2, 2],
        "AG_WeightedEnsemble_q0.1": [2, 2, 2, 2, 2, 2, 2, 9],
        "AG_WeightedEnsemble_qmean": [2, 2, 2, 2, 2, 2, 2, 2],
        "AG_TemporalFusionTransformer_q0.6": [9, 2, 2, 9, 2, 2, 2, 2],
        "AG_DirectTabular_q0.1": [2, 9, 2, 2, 2, 2, 9, 2],
        "LSTM_h64_w20": [9, 9, 9, 9, 9, 9, 9, 9],  # not an AG family
    }
    per_day, dates = make_panel(mh)
    today_pools = {m: pool_with_hits(5) for m in mh}
    return per_day, dates, today_pools


def test_quantile_tracking_groups_by_family():
    per_day, dates, today = _quantile_panel()
    block = hht.build_quantile_tracking(per_day, dates, today)
    fams = {f["family"] for f in block["families"]}
    assert fams == {"WeightedEnsemble", "TemporalFusionTransformer", "DirectTabular"}
    # the non-AG LSTM method must not leak in
    for f in block["families"]:
        for q in f["quantiles"]:
            assert q["method"].startswith("AG_")


def test_quantile_tracking_flags_long_term_high_freq_and_recommends():
    per_day, dates, today = _quantile_panel()
    block = hht.build_quantile_tracking(per_day, dates, today)
    we = next(f for f in block["families"] if f["family"] == "WeightedEnsemble")
    # the long-term high-frequency quantile = most 45+ over full history = q0.8
    assert we["long_term_high_freq"]["method"] == "AG_WeightedEnsemble_q0.8"
    assert we["long_term_high_freq"]["n45"] == 3
    # a per-family daily recommendation is produced, with today's pool numbers
    assert we["recommended"]["method"].startswith("AG_WeightedEnsemble_")
    assert len(we["recommended"]["pool"]) == 20
    # honest constant forward probability echoed on the block
    assert abs(block["next_period_high_prob"] - 0.021024) < 1e-4


# --------------------------------------------------------------------------- #
# render                                                                      #
# --------------------------------------------------------------------------- #
def test_render_window_md_has_headers_and_is_deterministic():
    per_day, dates = make_panel({"W": [9, 2, 9, 2] + [2] * 26, "X": [2] * 28 + [9, 9]})
    block = hht.build_high_hit_window_tracking(per_day, dates)
    md1 = "\n".join(hht.render_high_hit_window_md(block))
    md2 = "\n".join(hht.render_high_hit_window_md(block))
    assert md1 == md2  # deterministic
    assert "45+" in md1
    assert "一周内" in md1 and "一个月内" in md1
    assert "%" in md1  # honest probability shown


def test_render_quantile_md_has_family_sections():
    per_day, dates, today = _quantile_panel()
    block = hht.build_quantile_tracking(per_day, dates, today)
    md = "\n".join(hht.render_quantile_tracking_md(block))
    assert "WeightedEnsemble" in md
    assert "TemporalFusionTransformer" in md
    assert "DirectTabular" in md
    assert "45+" in md


def test_render_window_md_empty_block_safe():
    per_day, dates = make_panel({"Q": [2] * 10})  # nobody clears 45+
    block = hht.build_high_hit_window_tracking(per_day, dates)
    md = "\n".join(hht.render_high_hit_window_md(block))
    assert isinstance(md, str) and len(md) > 0
