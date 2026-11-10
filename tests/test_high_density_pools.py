"""E115 — tests for the high-density decorrelated multi-pool combiner.

User 2026-07-06: raise the observed frequency of 50%+ (and even 60%+) hit-rate
recommendations, with SMALLER pools whose hit density beats the size-20 track.

Honest math (E105/E112/E115: numbers are i.i.d., composition has no edge):
- a smaller pool has a strictly higher P(rate ≥ 50%) tail (relative variance),
- N pairwise-disjoint pools multiply the miss probabilities, so
  P(at least one pool ≥ 50%) = 1 - Π(1 - p_i) grows with N.
Both levers are pure combinatorics — no model claims involved.
"""

from __future__ import annotations

import os
import sys
from math import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Tools"))

import high_density_pools as hdp  # noqa: E402


# --------------------------------------------------------------------------- #
# Exact probability primitives
# --------------------------------------------------------------------------- #
def brute_p_rate_ge(n: int, rate: float) -> float:
    """Exact P(hit-rate ≥ rate) for a fixed size-n pool (hypergeometric)."""
    from math import ceil

    need = ceil(rate * n)
    denom = comb(80, n)
    return (
        sum(comb(20, h) * comb(60, n - h) for h in range(need, min(n, 20) + 1)) / denom
    )


def test_p_rate_ge_matches_bruteforce():
    for n in (8, 10, 12, 15, 20):
        for rate in (0.5, 0.6):
            assert abs(hdp.p_rate_ge(n, rate) - brute_p_rate_ge(n, rate)) < 1e-12


def test_smaller_pool_has_higher_50_tail():
    tails = [hdp.p_rate_ge(n, 0.5) for n in (20, 15, 12, 10, 8)]
    assert tails == sorted(tails)  # strictly improving as pool shrinks
    assert tails[0] < 0.005  # size-20 baseline ≈ 0.47%
    assert tails[-1] > 0.05  # size-8 ≥50% tail is > 5%


def test_p_any_independent_combiner():
    # 1 - (1-p)^N for equal pools; exact product otherwise
    assert abs(hdp.p_any([0.1, 0.1, 0.1]) - (1 - 0.9**3)) < 1e-12
    assert hdp.p_any([]) == 0.0
    assert abs(hdp.p_any([0.5, 0.2]) - (1 - 0.5 * 0.8)) < 1e-12


# --------------------------------------------------------------------------- #
# Disjoint pool construction from today's method votes
# --------------------------------------------------------------------------- #
def make_votes():
    """Vote counter where number k has 81-k votes (1 is hottest)."""
    return {n: 81 - n for n in range(1, 81)}


def test_build_disjoint_pools_shapes_and_disjointness():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=5, pool_size=12)
    assert len(pools) == 5
    seen: set[int] = set()
    for p in pools:
        assert len(p) == 12
        assert not (p & seen)  # pairwise disjoint
        seen |= p
    assert seen <= set(range(1, 81))


def test_build_disjoint_pools_round_robin_spreads_top_votes():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=4, pool_size=10)
    # the 4 hottest numbers (1..4) must land in 4 DIFFERENT pools
    for i, num in enumerate([1, 2, 3, 4]):
        assert num in pools[i]


def test_build_disjoint_pools_caps_at_universe():
    pools = hdp.build_disjoint_pools(make_votes(), n_pools=9, pool_size=10)
    # 9×10 = 90 > 80 → must cap pools rather than duplicate numbers
    total = sum(len(p) for p in pools)
    assert total <= 80
    seen: set[int] = set()
    for p in pools:
        assert not (p & seen)
        seen |= p


# --------------------------------------------------------------------------- #
# Report block
# --------------------------------------------------------------------------- #
def test_build_block_math_is_honest():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    assert block["n_pools"] == 5
    assert block["pool_size"] == 12
    p1 = hdp.p_rate_ge(12, 0.5)
    assert abs(block["p_single_50"] - p1) < 1e-12
    assert abs(block["p_any_50"] - 0.1972406734929405) < 1e-12  # exact, not 1-(1-p)^5
    assert block["p_any_50"] > block["p_single_50"]
    # 60% tail is also reported
    assert 0 < block["p_any_60"] < block["p_any_50"]
    assert len(block["pools"]) == 5


def test_render_md_mentions_key_numbers():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-06")
    assert "50%" in md and "60%" in md
    assert "2026-07-06" in md
    for p in block["pools"]:
        assert p["name"] in md


# --------------------------------------------------------------------------- #
# Size tradeoff (user-facing selection guide) — Part 1/3
# --------------------------------------------------------------------------- #
def test_size_tradeoff_smaller_pool_higher_tail_lower_expected():
    rows = hdp.size_tradeoff(sizes=(20, 12, 8), n_pools=5)
    by_size = {r["pool_size"]: r for r in rows}
    # smaller pool → higher single-pool P(>=50%), lower expected hits
    assert by_size[8]["p_single_50"] > by_size[12]["p_single_50"]
    assert by_size[12]["p_single_50"] > by_size[20]["p_single_50"]
    assert by_size[8]["expected_hits"] < by_size[20]["expected_hits"]
    # expected hits = 0.25 * size
    for s, r in by_size.items():
        assert abs(r["expected_hits"] - 0.25 * s) < 1e-9


def test_size_tradeoff_caps_pools_at_universe():
    # size-20 can host at most 80 // 20 = 4 disjoint pools, not 5
    rows = hdp.size_tradeoff(sizes=(20,), n_pools=5)
    row = rows[0]
    assert row["max_pools"] == 4
    assert row["n_pools"] == 4
    assert row["total_numbers"] == 80  # 4 * 20


def test_size_tradeoff_p_any_matches_closed_form():
    rows = hdp.size_tradeoff(sizes=(12,), n_pools=5)
    row = rows[0]
    # E152: exact (disjoint pools are negatively correlated), not 1-(1-p)^5 = 18.61%
    assert abs(row["p_any_50"] - 0.1972406734929405) < 1e-12


def test_render_md_states_independent_approximation_and_exact_value_separately():
    # 1-(1-4.04%)^5 is 18.61%; the exact value for five disjoint pools is 19.72%.
    # The report used to print the first formula with the second number.
    block = hdp.build_block(make_votes(), n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-06")
    math_line = next(line for line in md.splitlines() if line.startswith("- 数学:"))
    assert "1 - (1-4.04%)^5 = 18.61%" in math_line
    assert "精确值 P(至少一池≥50%) = 19.72%" in math_line
    assert "^5 = 19.72%" not in md
    assert "乘法下界" not in md
    assert abs(hdp.p_any([block["p_single_50"]] * 5) - 0.1861) < 5e-5


def test_render_md_includes_selection_guide():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-06")
    assert "选择指南" in md
    assert "需买号数" in md


# --------------------------------------------------------------------------- #
# Replay audit (observed frequency vs theoretical probability) — E120
# --------------------------------------------------------------------------- #
def write_amp(dir_path, numbers_lists):
    """Write a minimal ALL_METHODS_PREDICTIONS.json with the given pools."""
    import json as _json

    dir_path.mkdir(parents=True, exist_ok=True)
    payload = {"predictions": [{"numbers": nums} for nums in numbers_lists]}
    (dir_path / "ALL_METHODS_PREDICTIONS.json").write_text(_json.dumps(payload))


def test_replay_history_counts_any50_days(tmp_path):
    import csv as _csv

    fdir = tmp_path / "kl8"
    # two history days with votes; day1 winners overlap pool A heavily
    write_amp(fdir / "2026-01-01", [list(range(1, 21))])
    write_amp(fdir / "2026-01-02", [list(range(1, 21))])
    data_csv = tmp_path / "kl8_data.csv"
    with open(data_csv, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["issue", "date"] + [f"num_{i}" for i in range(1, 21)])
        # day1 draw = 1..20 → the hottest size-12 pool hits 12/12 (≥50%)
        w.writerow(["1", "2026-01-01"] + [str(n) for n in range(1, 21)])
        # day2 draw = 61..80 → hottest pools miss almost entirely
        w.writerow(["2", "2026-01-02"] + [str(n) for n in range(61, 81)])
    rep = hdp.replay_history(
        "2026-01-03", fdir, data_csv=data_csv, n_pools=1, pool_size=12
    )
    assert rep is not None
    assert rep["n_days"] == 2
    assert rep["n_any_50"] == 1  # only day1 clears 50%
    assert 0.0 <= rep["obs_any_50"] <= 1.0


def test_load_draws_dedupes_on_issue_first_wins(tmp_path):
    import csv as _csv

    data_csv = tmp_path / "kl8_data.csv"
    with open(data_csv, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["issue", "date"] + [f"num_{i}" for i in range(1, 21)])
        w.writerow(["1", "2026-01-01"] + [str(n) for n in range(1, 21)])
        # duplicate issue with a different draw must be ignored (E95: first wins)
        w.writerow(["1", "2026-01-01"] + [str(n) for n in range(61, 81)])
    draws = hdp.load_draws(data_csv)
    assert draws["2026-01-01"] == frozenset(range(1, 21))


def test_replay_history_none_when_no_history(tmp_path):
    data_csv = tmp_path / "kl8_data.csv"
    data_csv.write_text("issue,date," + ",".join(f"num_{i}" for i in range(1, 21)))
    rep = hdp.replay_history("2026-01-01", tmp_path / "kl8", data_csv=data_csv)
    assert rep is None


def test_replay_history_excludes_target_and_future(tmp_path):
    import csv as _csv

    fdir = tmp_path / "kl8"
    write_amp(fdir / "2026-01-05", [list(range(1, 21))])  # target date itself
    data_csv = tmp_path / "kl8_data.csv"
    with open(data_csv, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["issue", "date"] + [f"num_{i}" for i in range(1, 21)])
        w.writerow(["1", "2026-01-05"] + [str(n) for n in range(1, 21)])
    # target date's own draw must NOT be replayed (no leakage)
    rep = hdp.replay_history(
        "2026-01-05", fdir, data_csv=data_csv, n_pools=1, pool_size=12
    )
    assert rep is None


def test_render_md_includes_replay_audit_when_present():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    block["replay"] = {
        "n_days": 174,
        "n_any_50": 33,
        "n_any_60": 1,
        "obs_any_50": 0.1897,
        "obs_any_60": 0.0057,
        "mean_best_rate": 0.3567,
    }
    md = hdp.render_md(block, "2026-07-08")
    assert "历史回放审计" in md
    assert "吻合 ✅" in md  # 19.0% observed vs 18.6% theoretical → matches
    assert "174" in md


def test_render_md_no_replay_section_when_absent():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-08")
    assert "历史回放审计" not in md


# --------------------------------------------------------------------------- #
# Shrunk pools (size-10 / size-8 materialized blocks) — E121
# --------------------------------------------------------------------------- #
def test_build_shrink_blocks_shapes_and_disjointness():
    votes = make_votes()
    blocks = hdp.build_shrink_blocks(votes, n_pools=5, sizes=(10, 8))
    assert [b["pool_size"] for b in blocks] == [10, 8]
    for b in blocks:
        seen: set[int] = set()
        assert len(b["pools"]) == 5
        for e in b["pools"]:
            nums = set(e["numbers"])
            assert len(nums) == b["pool_size"]
            assert not (nums & seen)  # pairwise disjoint within the block
            seen |= nums
        # exact hypergeometric tails, identical math to the main block
        assert abs(b["p_single_50"] - hdp.p_rate_ge(b["pool_size"], 0.5)) < 1e-12
        assert b["p_any_50"] > b["p_single_50"]


def test_shrink_blocks_smaller_size_higher_tail():
    votes = make_votes()
    blocks = hdp.build_shrink_blocks(votes, n_pools=5, sizes=(10, 8))
    by_size = {b["pool_size"]: b for b in blocks}
    assert by_size[8]["p_single_50"] > by_size[10]["p_single_50"]


def test_shrink_pool_names_carry_size():
    votes = make_votes()
    blocks = hdp.build_shrink_blocks(votes, n_pools=5, sizes=(8,))
    names = [e["name"] for e in blocks[0]["pools"]]
    assert names == [f"S8-{chr(65 + i)}" for i in range(5)]


def test_render_md_includes_shrink_section_when_present():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    block["shrink"] = hdp.build_shrink_blocks(votes, n_pools=5, sizes=(10, 8))
    md = hdp.render_md(block, "2026-07-09")
    assert "进一步缩池" in md
    assert "S10-A" in md and "S8-A" in md
    # E121 honest verdict must be present
    assert "E121" in md


def test_render_md_no_shrink_section_when_absent():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    md = hdp.render_md(block, "2026-07-09")
    assert "进一步缩池" not in md


def test_shrink_blocks_render_replay_when_attached():
    votes = make_votes()
    block = hdp.build_block(votes, n_pools=5, pool_size=12)
    shrink = hdp.build_shrink_blocks(votes, n_pools=5, sizes=(8,))
    shrink[0]["replay"] = {
        "n_days": 177,
        "n_any_50": 85,
        "n_any_60": 23,
        "obs_any_50": 0.4802,
        "obs_any_60": 0.1299,
        "mean_best_rate": 0.4442,
    }
    block["shrink"] = shrink
    md = hdp.render_md(block, "2026-07-09")
    assert "48.02%" in md  # observed replay frequency surfaces in the report
