"""E150 fixed-ticket tracker: settlement, integrity, failures and pages."""

from datetime import datetime
import json
import subprocess

import pytest

from e150_helpers import (
    FROZEN,
    checked,
    draw_from,
    high_hit_entry,
    random_records,
    series,
)
from Tools import fixed_ticket_tracker as T
from Tools.fixed_ticket_pairs import head_to_head, settle_confirmatory
from Tools.fixed_ticket_report import render_failure
from Tools.fixed_tickets import ZONE

NOW = datetime(2026, 9, 27, 6, 0, tzinfo=ZONE)


def ten_of_ticket_one():
    """A draw holding pick-10 half 1A in full (a 10/10 bet)."""
    ticket = FROZEN["tickets"][0]
    rest = FROZEN["tickets"][1]["numbers"][:10]
    return {
        "issue": 2026259,
        "date": "2026-09-26",
        "numbers": ticket["pick10"]["A"] + rest,
    }


def test_score_draw_counts_hits_flags_and_partition_identity():
    record = T.score_draw(FROZEN, draw_from([8, 12, 0, 0]))
    assert [t["hits"] for t in record["tickets"]] == [8, 12, 0, 0]
    assert record["tickets"][0]["hit_numbers"] == FROZEN["tickets"][0]["numbers"][:8]
    assert record["any_of_first"]["3"] == {"ge8": True, "ge9": True, "ge10": True}
    only_first = T.score_draw(FROZEN, draw_from([8, 4, 4, 4]))
    assert only_first["any_of_first"]["4"] == {"ge8": True, "ge9": False, "ge10": False}
    fourth = T.score_draw(FROZEN, draw_from([4, 4, 3, 9]))
    assert fourth["any_of_first"]["3"]["ge8"] is False
    assert fourth["any_of_first"]["4"]["ge9"] is True
    assert sum(b["hits"] for b in record["pick10"]) == 20
    with pytest.raises(ValueError, match="invalid draw"):
        T.score_draw(FROZEN, {"issue": 1, "date": "x", "numbers": [1] * 20})


def test_pick10_prizes_use_table_and_announced_top_prize():
    announced = T.score_draw(FROZEN, ten_of_ticket_one(), top_prize=4_321_000.0)
    top = next(b for b in announced["pick10"] if b["ticket"] == 1 and b["half"] == "A")
    assert (top["hits"], top["prize"], top["top_prize_source"]) == (
        10,
        4_321_000.0,
        "announced",
    )
    missing = T.score_draw(FROZEN, ten_of_ticket_one())
    top = next(b for b in missing["pick10"] if b["ticket"] == 1 and b["half"] == "A")
    assert top["prize"] == 5_000_000 and top["top_prize_source"].endswith("audit")
    other = next(b for b in missing["pick10"] if b["ticket"] == 1 and b["half"] == "B")
    assert other["hits"] == 0 and other["prize"] == 2  # 选十中0 pays 2 yuan
    three = next(b for b in missing["pick10"] if b["ticket"] == 3 and b["half"] == "A")
    assert three["prize"] == 2 and "top_prize_source" not in three


def test_update_history_is_pure_idempotent_and_starts_at_the_freeze():
    before = draw_from([5, 5, 5, 5], issue=2026258, day="2026-09-25")
    first, later = series([[6, 5, 5, 4], [2, 8, 5, 5]])
    history = T.update_history(None, FROZEN, [before, first], {}, NOW)
    assert [r["issue"] for r in history["settled"]] == [2026259]
    again = T.update_history(history, FROZEN, [before, first], {}, datetime.now(ZONE))
    assert again == history and again is not history
    grown = T.update_history(history, FROZEN, [first, later], {}, NOW)
    assert [r["issue"] for r in grown["settled"]] == [2026259, 2026260]
    assert len(history["settled"]) == 1
    # The ledger is durable: a later source missing the newest row is not a gap.
    assert T.update_history(grown, FROZEN, [first], {}, NOW) == grown


def test_update_history_refuses_rewritten_or_foreign_records():
    history = T.update_history(None, FROZEN, [draw_from([6, 5, 5, 4])], {}, NOW)
    with pytest.raises(ValueError, match="changed; manual audit"):
        T.update_history(history, FROZEN, [draw_from([5, 5, 5, 5])], {}, NOW)
    with pytest.raises(ValueError, match="this freeze"):
        T.update_history({**history, "frozen_sha256": "x"}, FROZEN, [], {}, NOW)
    with pytest.raises(ValueError, match="timezone"):
        T.update_history(None, FROZEN, [], {}, datetime(2026, 9, 27))
    early = [draw_from([5, 5, 5, 5], day="2026-09-01")]
    with pytest.raises(ValueError, match="predates"):
        T.update_history(None, FROZEN, early, {}, NOW)


def test_update_history_refuses_gaps_renumbering_and_a_missing_start():
    rows = series([[5, 5, 5, 5], [6, 4, 5, 5], [4, 6, 5, 5]])
    history = T.update_history(None, FROZEN, rows[:2], {}, NOW)
    with pytest.raises(ValueError, match="series broken"):
        T.update_history(None, FROZEN, [rows[0], rows[2]], {}, NOW)
    renumbered = {**rows[1], "issue": 2026261}
    with pytest.raises(ValueError, match="series broken|renumbered"):
        T.update_history(history, FROZEN, [rows[0], renumbered], {}, NOW)
    with pytest.raises(ValueError, match="2026259 missing"):
        T.update_history(None, FROZEN, rows[1:], {}, NOW)
    same_day = {**rows[2], "date": rows[1]["date"]}
    with pytest.raises(ValueError, match="series broken"):
        T.update_history(None, FROZEN, [rows[0], rows[1], same_day], {}, NOW)


def test_year_boundary_needs_a_december_31_draw():
    T._check_sequence(
        [
            {"issue": 2026365, "date": "2026-12-31"},
            {"issue": 2027001, "date": "2027-01-01"},
        ]
    )
    with pytest.raises(ValueError, match="series broken"):
        T._check_sequence(
            [
                {"issue": 2026364, "date": "2026-12-30"},
                {"issue": 2027001, "date": "2027-01-01"},
            ]
        )


def test_ledger_records_are_rederived_and_anchored_at_the_freeze():
    history = T.update_history(None, FROZEN, series([[6, 5, 5, 4]]), {}, NOW)
    edited = json.loads(json.dumps(history))
    edited["settled"][0]["tickets"][0]["hits"] = 12
    with pytest.raises(ValueError, match="altered"):
        T.update_history(edited, FROZEN, [], {}, NOW)
    doubled = {**history, "settled": history["settled"] * 2}
    with pytest.raises(ValueError, match="twice"):
        T.update_history(doubled, FROZEN, [], {}, NOW)
    early = T.score_draw(FROZEN, draw_from([5] * 4, issue=2026258, day="2026-09-25"))
    inserted = {**history, "settled": [early, *history["settled"]]}
    with pytest.raises(ValueError, match="predates"):
        T.update_history(inserted, FROZEN, [], {}, NOW)
    second = T.update_history(None, FROZEN, series([[5] * 4] * 2), {}, NOW)
    headless = {**second, "settled": second["settled"][1:]}
    with pytest.raises(ValueError, match="does not start"):
        T.update_history(headless, FROZEN, [], {}, NOW)


def test_late_announced_top_prize_replaces_only_the_nominal_cap():
    draw = ten_of_ticket_one()
    history = T.update_history(None, FROZEN, [draw], {}, NOW)
    flagged = [b for b in history["settled"][0]["pick10"] if "top_prize_source" in b]
    assert [b["top_prize_source"] for b in flagged] == ["nominal_cap_needs_audit"]
    updated = T.update_history(history, FROZEN, [draw], {2026259: 3_000_000.0}, NOW)
    top = next(b for b in updated["settled"][0]["pick10"] if "top_prize_source" in b)
    assert (top["prize"], top["top_prize_source"]) == (3_000_000.0, "announced")
    assert flagged[0]["prize"] == 5_000_000  # the input history is untouched
    # Another edited bet is not excused by the pending top-prize refresh.
    edited = json.loads(json.dumps(history))
    edited["settled"][0]["pick10"][2]["prize"] = 999
    with pytest.raises(ValueError, match="altered"):
        T.update_history(edited, FROZEN, [draw], {2026259: 3_000_000.0}, NOW)


def test_target_issue_known_inferred_and_new_year():
    draws = [
        {"issue": 2026258, "date": "2026-09-25"},
        {"issue": 2026259, "date": "2026-09-26"},
    ]
    assert T.target_issue(draws, "2026-09-26") == (2026259, False)
    assert T.target_issue(draws, "2026-09-27") == (2026260, True)
    assert T.target_issue(draws, "2027-01-01") == (2027001, True)
    assert T.target_issue(draws, "2026-01-01") == (None, True)


def test_load_top_prizes_reads_plausible_winning_draws_only(tmp_path):
    path = tmp_path / "draws.csv"
    path.write_text(
        "issue,date,extra_3,extra_4\n"
        '2026259,2026-09-26,2,"4,500,000.00"\n'
        "2026260,2026-09-27,0,0.0\n"
        "2026261,2026-09-28,1,9000000\n"
        "2026262,2026-09-29,27,8000\n"  # a shifted 9-hit tier, not a top prize
        "2026263,2026-09-30,,\n",
        encoding="utf-8",
    )
    assert T.load_top_prizes(path) == {2026259: 4_500_000.0}


def write_csv(path, draws):
    header = "issue,date," + ",".join(f"num_{i}" for i in range(1, 21))
    lines = [header + ",extra_3,extra_4"]
    for draw in draws:
        numbers = ",".join(map(str, draw["numbers"]))
        lines.append(f"{draw['issue']},{draw['date']},{numbers},0,0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def no_network(cmd, **kwargs):
    raise AssertionError("no GitHub or git call expected")


def write_e148(out, entries=None):
    """A non-empty E148 ledger; its default entry predates the fixed tickets."""
    out.mkdir(parents=True, exist_ok=True)
    if entries is None:
        entries = [high_hit_entry(2026258, "2026-09-25")]
    (out / T.HIGH_HIT_HISTORY).write_text(json.dumps({"entries": entries}))


def at(day):
    return datetime.fromisoformat(f"{day}T06:00:00").replace(tzinfo=ZONE)


def test_run_writes_ledger_tracker_and_dated_pages(tmp_path):
    before = draw_from([5, 5, 5, 5], issue=2026258, day="2026-09-25")
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    write_csv(data, [before])
    write_e148(out)
    T.run("2026-09-26", data, out, runner=no_network, now=NOW)
    page = (out / "2026-09-26" / T.DAILY_FILE).read_text()
    assert (
        "按数据中最后一期推算为第 **2026259** 期" in page and "尚无本期开奖数据" in page
    )
    assert "私有仓库" in page and "公开" not in page
    for ticket in FROZEN["tickets"]:
        assert " ".join(f"{n:02d}" for n in ticket["numbers"]) in page
    assert "尚无已结算" in (out / T.TRACKER_FILE).read_text()

    first, second = series([[8, 4, 4, 4], [5, 5, 5, 5]])
    write_csv(data, [before, first, second])
    T.run("2026-09-28", data, out, runner=no_network, now=NOW)
    old = (out / "2026-09-26" / T.DAILY_FILE).read_text()
    assert "本日开奖第 **2026259** 期" in old
    assert "## 本期结果：第 2026259 期（2026-09-26）" in old and "|1|8|" in old
    assert "当日无 E148 三票记录" in old
    today = (out / "2026-09-28" / T.DAILY_FILE).read_text()
    assert "## 上一期：第 2026260 期（2026-09-27）" in today
    tracker = (out / T.TRACKER_FILE).read_text()
    assert "已结算 2 期" in tracker and "当前 2/150" in tracker
    assert "|2026259|[2026-09-26](2026-09-26/FIXED_TICKETS.md)|8|4|4|4|" in tracker
    for text in (old, today, tracker):
        assert "p =" not in text and "Holm" not in text  # no p-values before 150
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259, 2026260]


def test_a_day_without_a_draw_is_marked_once_a_later_draw_settles(tmp_path):
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    first = draw_from([5, 5, 5, 5])
    write_csv(data, [first])
    write_e148(out)
    T.run("2026-09-27", data, out, runner=no_network, now=NOW)
    closed = (out / "2026-09-27" / T.DAILY_FILE).read_text()
    assert (
        "按数据中最后一期推算为第 **2026260** 期" in closed
        and "尚无本期开奖数据" in closed
    )
    reopened = draw_from([4, 6, 5, 5], issue=2026260, day="2026-09-29")
    write_csv(data, [first, reopened])
    T.run("2026-09-30", data, out, runner=no_network, now=at("2026-09-30"))
    closed = (out / "2026-09-27" / T.DAILY_FILE).read_text()
    assert "本日没有开奖" in closed and "尚无本期开奖数据" not in closed
    assert (
        "下一次开奖是第 2026260 期（[2026-09-29](../2026-09-29/FIXED_TICKETS.md)）"
        in closed
    )
    assert (
        "本日开奖第 **2026260** 期" in (out / "2026-09-29" / T.DAILY_FILE).read_text()
    )


def test_run_rejects_bad_or_early_dates_without_writing(tmp_path):
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    write_csv(data, [draw_from([5] * 4)])
    for bad in ("2026-9-27", "../x", "2026-09-25", "2026-12-25"):
        with pytest.raises(ValueError):
            T.run(bad, data, out, runner=no_network, now=NOW)
    assert not out.exists()


def test_run_failure_keeps_ledger_and_replaces_only_the_failure_banner(tmp_path):
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    rows = series([[8, 4, 4, 4], [5, 5, 5, 5]])
    write_csv(data, rows)
    out.mkdir()
    (out / T.HIGH_HIT_HISTORY).write_text(json.dumps({"entries": [{"analysis": None}]}))
    with pytest.raises(RuntimeError, match="E148 同期对比暂停"):
        T.run("2026-09-28", data, out, runner=no_network, now=NOW)
    ledger = (out / T.HISTORY_FILE).read_text()
    write_csv(data, [rows[0], {**rows[1], "numbers": rows[0]["numbers"]}])
    for attempt in range(2):
        with pytest.raises(ValueError, match="changed"):
            T.run("2026-09-29", data, out, runner=no_network, now=at("2026-09-29"))
        tracker = (out / T.TRACKER_FILE).read_text()
        assert tracker.count(T.FAILURE_BANNER) == 1
        # The failure leads; the earlier E148 notice stays below it.
        banners = [line for line in tracker.splitlines() if line.startswith("> ⚠️")]
        assert banners[0].startswith(T.FAILURE_BANNER) and "E148" in banners[1]
    assert (out / T.HISTORY_FILE).read_text() == ledger
    assert "固定票结算失败" in (out / "2026-09-29" / T.DAILY_FILE).read_text()
    assert "manual" in render_failure("2026-09-29", "manual audit")
    # Once the data is repaired, every page is re-rendered without the banners.
    write_csv(data, rows)
    write_e148(out)
    T.run("2026-09-29", data, out, runner=no_network, now=at("2026-09-29"))
    assert "> ⚠️" not in (out / T.TRACKER_FILE).read_text()
    assert "> ⚠️" not in (out / "2026-09-29" / T.DAILY_FILE).read_text()


def test_malformed_e148_ledger_never_blocks_the_fixed_settlement(tmp_path):
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    draw = draw_from([8, 4, 4, 4])
    write_csv(data, [draw])
    out.mkdir()
    (out / T.HIGH_HIT_HISTORY).write_text(json.dumps({"entries": [{"analysis": None}]}))
    with pytest.raises(RuntimeError, match="E148 同期对比暂停"):
        T.run("2026-09-27", data, out, runner=no_network, now=NOW)
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259]
    assert "E148 同期对比暂停" in (out / T.TRACKER_FILE).read_text()
    assert "E148 同期对比暂停" in (out / "2026-09-27" / T.DAILY_FILE).read_text()
    assert (
        "## 本期结果：第 2026259 期" in (out / "2026-09-26" / T.DAILY_FILE).read_text()
    )


def test_unreadable_push_log_is_an_error_and_blocks_the_freeze(tmp_path, monkeypatch):
    root = tmp_path
    out = root / "Forecasted" / "kl8"
    data = tmp_path / "kl8.csv"
    draw = draw_from([8, 4, 4, 4])
    write_csv(data, [draw])
    out.mkdir(parents=True)
    entry = high_hit_entry(draw["issue"], draw["date"], draw["numbers"])
    (out / T.HIGH_HIT_HISTORY).write_text(json.dumps({"entries": [entry]}))
    seen = []

    def spy(history, frozen, pairs, now, inputs_ok):
        seen.append(inputs_ok)
        return settle_confirmatory(history, frozen, pairs, now, inputs_ok)

    def gh_down(cmd, **kwargs):
        assert cmd[0] == "gh"
        return subprocess.CompletedProcess(cmd, 1, "", "HTTP 401: Bad credentials")

    monkeypatch.setattr(T, "settle_confirmatory", spy)
    with pytest.raises(RuntimeError, match="GitHub 推送记录不可用"):
        T.run("2026-09-27", data, out, root=root, runner=gh_down, now=NOW)
    assert seen == [False]
    assert "Bad credentials" in (out / "2026-09-27" / T.DAILY_FILE).read_text()
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259]
    assert not saved.get("publication_checks") and "confirmatory" not in saved
    tracker = (out / T.TRACKER_FILE).read_text()
    assert "尚未核实推送时间 1 期" in tracker


def test_tracker_renders_the_frozen_confirmatory_and_audit_flag(tmp_path):
    records = random_records(150)
    record = records[-1]
    record["pick10"][0] = {
        **record["pick10"][0],
        "hits": 10,
        "prize": 5_000_000,
        "top_prize_source": "nominal_cap_needs_audit",
    }
    history = {"settled": records}
    tests = settle_confirmatory(history, FROZEN, [], NOW, True)
    T.write_reports(tmp_path, FROZEN, history, [], tests, "2026-09-26", [], None)
    tracker = (tmp_path / T.TRACKER_FILE).read_text()
    assert (
        "**主检验：未检验**" in tracker and "次要：四张固定票上的开奖均匀性" in tracker
    )
    assert "Holm p" in tracker and f"于 {NOW.isoformat()} 计算并冻结" in tracker
    assert "需人工核对" in tracker


@pytest.mark.parametrize("ledger", [None, "null", '{"entries": []}'])
def test_missing_or_empty_e148_ledger_is_an_error_and_blocks_the_freeze(
    tmp_path, monkeypatch, ledger
):
    data, out = tmp_path / "kl8.csv", tmp_path / "kl8"
    write_csv(data, [draw_from([5] * 4)])
    out.mkdir()
    if ledger is not None:
        (out / T.HIGH_HIT_HISTORY).write_text(ledger)
    seen = []

    def spy(history, frozen, pairs, now, inputs_ok):
        seen.append(inputs_ok)
        return settle_confirmatory(history, frozen, pairs, now, inputs_ok)

    monkeypatch.setattr(T, "settle_confirmatory", spy)
    with pytest.raises(RuntimeError, match="E148 账本缺失或为空"):
        T.run("2026-09-27", data, out, runner=no_network, now=NOW)
    assert seen == [False]
    assert "E148 账本缺失或为空" in (out / T.TRACKER_FILE).read_text()
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259]


def test_pairs_after_the_150_draw_window_are_labelled_descriptive(tmp_path):
    records = random_records(152)
    entries = [
        high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records[149:]
    ]
    pairs = head_to_head(records, {"entries": entries}, checked(entries))
    history = {"settled": records}
    T.write_reports(
        tmp_path, FROZEN, history, pairs, None, records[-1]["date"], [], None
    )
    inside, outside = records[149], records[150]
    page = (tmp_path / outside["date"] / T.DAILY_FILE).read_text()
    current, previous = page.split("## 上一期")
    assert "在前 150 期之外，只作描述" in current and "计入主检验" not in current
    assert "；计入主检验。" in previous
    rows = {
        line.split("|")[1]: line
        for line in (tmp_path / T.TRACKER_FILE).read_text().splitlines()
        if line.startswith("|2026") or line.startswith("|2027")
    }
    assert rows[str(outside["issue"])].endswith("（窗口外）|")
    assert "窗口外" not in rows[str(inside["issue"])]
