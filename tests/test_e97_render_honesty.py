"""E97 multi-ticket Markdown must state exact tail odds, not the old 35-50% claims."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))

import e97_multi_ticket as mt  # noqa: E402
import e97_p5_multi_ticket as p5  # noqa: E402

P3 = list(range(1, 21))


def three(p1=(), p2=()):
    return mt.MultiTicketOutput(
        date="2026-09-24",
        p1_name="seed" if p1 else "",
        p1_pool=list(p1),
        p2_name="seed2" if p2 else "",
        p2_pool=list(p2),
        p3_name="statistical",
        p3_pool=P3,
        pairwise_jaccards={"p1_p2": 0.0, "p1_p3": 0.0, "p2_p3": 0.0},
        union_size=20,
        intersection_size=0,
        diagnostic={"n_ranked_seeds": 0},
    )


def test_three_ticket_markdown_uses_exact_odds_and_explains_empty_pools():
    md = mt.render_md(three())
    for stale in ("49%", "35-50%", "≈ 20%"):
        assert stale not in md
    assert "0.47%" in md  # one real 20-number pool: P(>=10/20)
    assert "7.09%" in md
    assert "30%" in md  # why P1/P2 are empty
    assert "| p1_p2 | — |" in md
    assert "| p2_p3 | — |" in md


def test_three_disjoint_pools_report_the_combined_exact_tail():
    md = mt.render_md(three(range(21, 41), range(41, 61)))
    assert "1.42%" in md and "21.10%" in md
    assert "| p1_p2 | 0.000 |" in md


def test_five_ticket_markdown_has_no_stale_claim_or_missing_labels():
    out = p5.P5MultiTicketOutput(
        date="2026-09-24",
        pools=[
            {"label": "P3", "name": "a", "size": 20, "pool": P3},
            {"label": "P4", "name": "b", "size": 20, "pool": list(range(11, 31))},
        ],
        pairwise_jaccards={"P3_P4": 1 / 3},
        union_size=30,
        intersection_size=10,
        pairwise_jaccard_mean=1 / 3,
        diagnostic={},
    )
    md = p5.render_md(out)
    assert "≈ 40%" not in md
    usage = md.split("## 💡 用法")[1]
    assert "P3+P4" in usage and "P1" not in usage and "P5" not in usage
    assert "0.47%" in md


def test_five_selector_honours_cap_and_never_repeats_a_pool():
    a, b = set(range(1, 21)), set(range(41, 61))
    near = set(range(1, 19)) | {79, 80}  # jaccard with a = 18/22
    picked = p5.select_anti_correlated_five(
        [("P3_a", a), ("P4_b", b), ("P5_dup", set(b)), ("P6_near", near)],
        jaccard_cap=0.4,
    )
    assert [name for name, _ in picked] == ["P3_a", "P4_b"]


def test_p5_uses_first_option_the_capped_selector_accepts():
    base = [("P3_a", set(range(1, 21))), ("P4_b", set(range(41, 61)))]
    alt = ("P5_xlstm_cov_consensus", set(range(21, 41)))
    # 2026-09-25: AG pool shared 19/20 numbers with P4 (jaccard 0.905), so
    # the cap rejected it; the xLSTM alternate must then be tried.
    near = ("P5_ag_bonferroni", set(range(42, 61)) | {80})
    names = [n for n, _ in p5.select_with_p5_fallback(base, [near, alt], 0.4)]
    assert names == ["P3_a", "P4_b", "P5_xlstm_cov_consensus"]
    own = ("P5_ag_bonferroni", set(range(61, 81)))
    names = [n for n, _ in p5.select_with_p5_fallback(base, [own, alt], 0.4)]
    assert names == ["P3_a", "P4_b", "P5_ag_bonferroni"]
    dup = ("P5_ag_bonferroni", set(range(41, 61)))
    names = [n for n, _ in p5.select_with_p5_fallback(base, [dup], 0.4)]
    assert names == ["P3_a", "P4_b"]
    assert p5.select_with_p5_fallback(base, [], 0.4) == base


def test_three_ticket_note_names_only_the_empty_pool():
    md = mt.render_md(three(p1=range(21, 41)))
    assert "P2 为空" in md and "P1/P2 为空" not in md
