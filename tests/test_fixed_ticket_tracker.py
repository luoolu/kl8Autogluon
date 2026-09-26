"""E150 fixed-ticket tracker: settlement, exact statistics and rendering."""

from datetime import datetime
import json
from math import comb

import numpy as np
import pytest
from scipy.stats import hypergeom

from Tools import fixed_ticket_tracker as T
from Tools.fixed_tickets import ZONE, load_frozen
from Tools.high_hit_daily_tracker import _addendum_hash

NOW = datetime(2026, 9, 27, 6, 0, tzinfo=ZONE)


@pytest.fixture(scope="module")
def frozen():
    return load_frozen()


def draw_from(frozen, counts, issue=2026259, date="2026-09-26"):
    """A draw taking the first counts[i] numbers of ticket i (sum 20)."""
    numbers = [
        n for ticket, k in zip(frozen["tickets"], counts) for n in ticket["numbers"][:k]
    ]
    assert len(numbers) == 20
    return {"issue": issue, "date": date, "numbers": numbers}


def test_score_draw_counts_hits_flags_and_partition_identity(frozen):
    record = T.score_draw(frozen, draw_from(frozen, [8, 12, 0, 0]))
    assert [t["hits"] for t in record["tickets"]] == [8, 12, 0, 0]
    assert record["tickets"][0]["hit_numbers"] == frozen["tickets"][0]["numbers"][:8]
    assert record["any_of_first"]["3"] == {"ge8": True, "ge9": True, "ge10": True}
    only_first = T.score_draw(frozen, draw_from(frozen, [8, 4, 4, 4]))
    assert only_first["any_of_first"]["4"] == {"ge8": True, "ge9": False, "ge10": False}
    fourth = T.score_draw(frozen, draw_from(frozen, [4, 4, 3, 9]))
    assert fourth["any_of_first"]["3"]["ge8"] is False
    assert fourth["any_of_first"]["4"]["ge9"] is True
    assert sum(b["hits"] for b in record["pick10"]) == 20
    with pytest.raises(ValueError, match="invalid draw"):
        T.score_draw(frozen, {"issue": 1, "date": "x", "numbers": [1] * 20})


def test_pick10_prizes_use_table_and_announced_top_prize(frozen):
    ticket = frozen["tickets"][0]
    rest = [n for n in frozen["tickets"][1]["numbers"][:10]]
    draw = {
        "issue": 2026259,
        "date": "2026-09-26",
        "numbers": ticket["pick10"]["A"] + rest,
    }
    announced = T.score_draw(frozen, draw, top_prize=4_321_000.0)
    top = next(b for b in announced["pick10"] if b["ticket"] == 1 and b["half"] == "A")
    assert (top["hits"], top["prize"], top["top_prize_source"]) == (
        10,
        4_321_000.0,
        "announced",
    )
    missing = T.score_draw(frozen, draw)
    top = next(b for b in missing["pick10"] if b["ticket"] == 1 and b["half"] == "A")
    assert top["prize"] == 5_000_000 and top["top_prize_source"].endswith("audit")
    other = next(b for b in missing["pick10"] if b["ticket"] == 1 and b["half"] == "B")
    assert other["hits"] == 0 and other["prize"] == 2  # 选十中0 pays 2 yuan
    three = next(b for b in missing["pick10"] if b["ticket"] == 3 and b["half"] == "A")
    assert three["prize"] == 2 and "top_prize_source" not in three


def test_update_history_is_pure_idempotent_and_starts_at_the_freeze(frozen):
    before = draw_from(frozen, [5, 5, 5, 5], issue=2026258, date="2026-09-25")
    first = draw_from(frozen, [6, 5, 5, 4])
    history = T.update_history(None, frozen, [before, first], {}, NOW)
    assert [r["issue"] for r in history["settled"]] == [2026259]
    again = T.update_history(history, frozen, [before, first], {}, datetime.now(ZONE))
    assert again == history
    assert history is not again
    later = draw_from(frozen, [2, 8, 5, 5], issue=2026260, date="2026-09-27")
    grown = T.update_history(history, frozen, [first, later], {}, NOW)
    assert [r["issue"] for r in grown["settled"]] == [2026259, 2026260]
    assert len(history["settled"]) == 1


def test_update_history_refuses_rewritten_or_foreign_records(frozen):
    history = T.update_history(None, frozen, [draw_from(frozen, [6, 5, 5, 4])], {}, NOW)
    rewritten = draw_from(frozen, [5, 5, 5, 5])
    with pytest.raises(ValueError, match="manual audit"):
        T.update_history(history, frozen, [rewritten], {}, NOW)
    with pytest.raises(ValueError, match="another freeze|this freeze"):
        T.update_history({**history, "frozen_sha256": "x"}, frozen, [], {}, NOW)
    with pytest.raises(ValueError, match="timezone"):
        T.update_history(None, frozen, [], {}, datetime(2026, 9, 27))
    early = draw_from(frozen, [5, 5, 5, 5], issue=2026300, date="2026-09-01")
    with pytest.raises(ValueError, match="predates"):
        T.update_history(None, frozen, [early], {}, NOW)


@pytest.mark.parametrize("hits", [[5], [9], [2, 3], [5, 7, 8, 6]])
def test_mean_hits_pvalue_matches_direct_enumeration(hits):
    pmf = hypergeom.pmf(np.arange(21), 80, 20, 20)
    total = np.ones(1)
    for _ in hits:
        total = np.convolve(total, pmf)
    s = sum(hits)
    expected = min(1.0, 2 * min(total[: s + 1].sum(), total[s:].sum()))
    assert T.mean_hits_pvalue(hits) == pytest.approx(expected, rel=1e-12)
    assert T._sum_pmf(len(hits)).sum() == pytest.approx(1.0, abs=1e-12)


def test_sum_distribution_has_hypergeometric_moments():
    pmf = T._sum_pmf(30)
    support = np.arange(len(pmf))
    mean = (support * pmf).sum()
    variance = ((support - mean) ** 2 * pmf).sum()
    assert mean == pytest.approx(150, abs=1e-9)
    assert variance == pytest.approx(30 * 20 * 0.25 * 0.75 * 60 / 79, rel=1e-9)


def test_holm_step_down():
    assert T.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert T.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_summarize_expected_counts_and_pick10_accounting(frozen):
    records = [
        T.score_draw(frozen, draw_from(frozen, counts, issue=2026259 + i))
        for i, counts in enumerate([[8, 4, 4, 4], [5, 5, 5, 5], [3, 9, 4, 4]])
    ]
    summary = T.summarize(records, frozen)
    first = summary["tickets"][0]
    assert first["mean_hits"] == pytest.approx(16 / 3)
    assert first["ge8"]["count"] == 1
    assert first["ge8"]["expected"] == pytest.approx(3 * hypergeom.sf(7, 80, 20, 20))
    assert summary["any_of_first"]["3"]["ge8"]["count"] == 2
    assert summary["any_of_first"]["3"]["ge9"]["count"] == 1
    pick10 = summary["pick10"]
    assert pick10["bets"] == 24 and pick10["cost"] == 48
    assert pick10["prize"] == sum(b["prize"] for r in records for b in r["pick10"])
    p0 = comb(60, 10) / comb(80, 10)
    assert pick10["tiers"]["0"]["expected"] == pytest.approx(24 * p0)


def _high_hit_entry(issue, numbers, tickets_hits, kind="local_pre_draw", **extra):
    addendum = {
        "recorded_at": "2026-09-27T05:35:00+08:00",
        "record_kind": kind,
        "payload": {"k": 3, "tickets": []},
    }
    addendum["record_sha256"] = _addendum_hash(addendum)
    tickets = [
        {"size": 20, "hits": h, "ge40": h >= 8, "ge45": h >= 9} for h in tickets_hits
    ]
    return {
        "analysis": {"target_issue": issue},
        "disjoint_tickets": addendum,
        "settlement": {
            "draw": {"issue": issue, "numbers": sorted(numbers)},
            "disjoint_tickets": {
                "tickets": tickets,
                "hits": sum(tickets_hits),
                "any40": any(h >= 8 for h in tickets_hits),
                "any45": any(h >= 9 for h in tickets_hits),
            },
        },
        **extra,
    }


def test_head_to_head_pairs_only_predraw_settled_same_issue(frozen):
    a = T.score_draw(frozen, draw_from(frozen, [8, 4, 4, 4]))
    b = T.score_draw(frozen, draw_from(frozen, [5, 5, 5, 5], issue=2026260))
    ledger = {
        "entries": [
            _high_hit_entry(2026259, a["numbers"], [4, 5, 6]),
            _high_hit_entry(2026260, b["numbers"], [9, 3, 3]),
            _high_hit_entry(2026261, b["numbers"], [9, 3, 3]),  # not yet settled here
            _high_hit_entry(2026258, a["numbers"], [9, 3, 3], kind="retrospective"),
            _high_hit_entry(
                2026262, a["numbers"], [9, 3, 3], target_resolution={"status": "x"}
            ),
        ]
    }
    pairs = T.head_to_head([a, b], ledger)
    assert [p["issue"] for p in pairs] == [2026259, 2026260]
    assert (pairs[0]["fixed_any40"], pairs[0]["daily_any40"]) == (True, False)
    assert (pairs[1]["fixed_any45"], pairs[1]["daily_any45"]) == (False, True)
    assert pairs[0]["fixed_hits"] == 16 and pairs[0]["daily_hits"] == 15
    result = T.compare(pairs)
    assert result["any40"]["fixed_only"] == 1 and result["any40"]["daily_only"] == 1
    assert result["any40"]["p"] == pytest.approx(1.0)
    assert T.head_to_head([a], None) == []
    assert T.compare([]) == {"n": 0}


def test_head_to_head_rejects_tampered_or_mismatched_ledgers(frozen):
    a = T.score_draw(frozen, draw_from(frozen, [8, 4, 4, 4]))
    tampered = _high_hit_entry(2026259, a["numbers"], [4, 5, 6])
    tampered["disjoint_tickets"]["record_kind"] = "local_pre_draw"
    tampered["disjoint_tickets"]["payload"]["k"] = 4
    with pytest.raises(ValueError, match="hash"):
        T.head_to_head([a], {"entries": [tampered]})
    other = T.score_draw(frozen, draw_from(frozen, [5, 5, 5, 5]))
    mismatch = _high_hit_entry(2026259, other["numbers"], [4, 5, 6])
    with pytest.raises(ValueError, match="differs"):
        T.head_to_head([a], {"entries": [mismatch]})


def test_confirmatory_runs_once_150_draws_are_settled(frozen):
    rng = np.random.default_rng(0)
    records = []
    for i in range(T.CONFIRMATORY_N + 5):
        numbers = sorted(rng.choice(np.arange(1, 81), 20, replace=False).tolist())
        draw = {"issue": 2026259 + i, "date": "2026-10-01", "numbers": numbers}
        records.append(T.score_draw(frozen, draw))
    assert T.confirmatory(records[:149], frozen, []) is None
    result = T.confirmatory(records, frozen, [])
    assert result["n"] == 150 and len(result["tests"]) == 13
    assert all(t["p_holm"] >= t["p"] for t in result["tests"])
    # With no same-issue pairs the three comparisons cannot reject.
    assert [t["p"] for t in result["tests"][-3:]] == [1.0, 1.0, 1.0]


def test_target_issue_known_next_and_new_year():
    draws = [
        {"issue": 2026258, "date": "2026-09-25"},
        {"issue": 2026259, "date": "2026-09-26"},
    ]
    assert T.target_issue(draws, "2026-09-26") == 2026259
    assert T.target_issue(draws, "2026-09-27") == 2026260
    assert T.target_issue(draws, "2027-01-01") == 2027001
    assert T.target_issue(draws, "2026-01-01") is None


def test_load_top_prizes_reads_winning_draws_only(tmp_path):
    path = tmp_path / "draws.csv"
    path.write_text(
        "issue,date,extra_3,extra_4\n"
        '2026259,2026-09-26,2,"4,500,000.00"\n'
        "2026260,2026-09-27,0,0.0\n"
        "2026261,2026-09-28,1,9000000\n"
        "2026262,2026-09-29,,\n",
        encoding="utf-8",
    )
    assert T.load_top_prizes(path) == {2026259: 4_500_000.0}


def test_reports_render_before_and_after_settlement(frozen, tmp_path):
    history = T.update_history(None, frozen, [], {}, NOW)
    T.write_reports(tmp_path, frozen, history, None, "2026-09-26", 2026259)
    daily = (tmp_path / "2026-09-26" / T.DAILY_FILE).read_text()
    assert "第 **2026259** 期" in daily and "尚无已结算" in daily
    for ticket in frozen["tickets"]:
        assert T._numbers(ticket["numbers"]) in daily
    assert "28.03%" in daily and "不是预测" in daily
    assert "尚无已结算" in (tmp_path / T.TRACKER_FILE).read_text()

    draw = draw_from(frozen, [8, 4, 4, 4])
    history = T.update_history(history, frozen, [draw], {}, NOW)
    ledger = {"entries": [_high_hit_entry(2026259, draw["numbers"], [4, 5, 6])]}
    T.write_reports(tmp_path, frozen, history, ledger, "2026-09-27", 2026260)
    daily = (tmp_path / "2026-09-27" / T.DAILY_FILE).read_text()
    assert "最近一期：第 2026259 期" in daily and "|1|8|" in daily
    tracker = (tmp_path / T.TRACKER_FILE).read_text()
    assert "已结算 1 期" in tracker and "当前 1/150" in tracker
    assert "|2026259|[2026-09-26](2026-09-26/FIXED_TICKETS.md)|8|4|4|4|" in tracker
    saved = json.loads((tmp_path / T.HISTORY_FILE).read_text())
    assert saved == history


def test_late_announced_top_prize_replaces_the_nominal_cap(frozen):
    ticket = frozen["tickets"][0]
    rest = frozen["tickets"][1]["numbers"][:10]
    draw = {
        "issue": 2026259,
        "date": "2026-09-26",
        "numbers": ticket["pick10"]["A"] + rest,
    }
    history = T.update_history(None, frozen, [draw], {}, NOW)
    flagged = [b for b in history["settled"][0]["pick10"] if "top_prize_source" in b]
    assert [b["top_prize_source"] for b in flagged] == ["nominal_cap_needs_audit"]
    updated = T.update_history(history, frozen, [draw], {2026259: 3_000_000.0}, NOW)
    top = next(b for b in updated["settled"][0]["pick10"] if "top_prize_source" in b)
    assert (top["prize"], top["top_prize_source"]) == (3_000_000.0, "announced")
    assert T.summarize(updated["settled"], frozen)["pick10"]["needs_audit"] == 0
    assert flagged[0]["prize"] == 5_000_000  # the input history is untouched
