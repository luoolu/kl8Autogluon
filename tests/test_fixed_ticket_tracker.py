"""E150 fixed-ticket tracker: settlement, integrity, statistics and pages."""

from datetime import datetime, timezone
import json
from math import comb
import subprocess

import numpy as np
import pytest
from scipy.stats import hypergeom

from Tools import fixed_ticket_tracker as T
from Tools.fixed_ticket_report import render_failure
from Tools.fixed_tickets import CONFIRMATORY_GRACE, ZONE, load_frozen
from Tools.high_hit_daily_tracker import _addendum_hash

NOW = datetime(2026, 9, 27, 6, 0, tzinfo=ZONE)
DAILY = [list(range(1, 21)), list(range(21, 41)), list(range(41, 61))]


@pytest.fixture(scope="module")
def frozen():
    return load_frozen()


def draw_from(frozen, counts, issue=2026259, date="2026-09-26"):
    """A draw taking the first counts[i] numbers of fixed ticket i (sum 20)."""
    numbers = [
        n for ticket, k in zip(frozen["tickets"], counts) for n in ticket["numbers"][:k]
    ]
    assert len(numbers) == 20
    return {"issue": issue, "date": date, "numbers": numbers}


def series(frozen, rows, first=2026259, day=26):
    return [
        draw_from(frozen, counts, issue=first + i, date=f"2026-09-{day + i:02d}")
        for i, counts in enumerate(rows)
    ]


def high_hit_entry(issue, date, numbers, tickets=DAILY, kind="local_pre_draw", **extra):
    addendum = {
        "recorded_at": f"{date}T05:35:00+08:00",
        "record_kind": kind,
        "payload": {"k": 3, "tickets": [{"numbers": t} for t in tickets]},
    }
    addendum["record_sha256"] = _addendum_hash(addendum)
    return {
        "record_kind": kind,
        "analysis": {"target_issue": issue, "target_date": date},
        "disjoint_tickets": addendum,
        "settlement": {"draw": {"issue": issue, "numbers": sorted(numbers)}},
        **extra,
    }


def checked(entries, before_draw=True):
    return {
        str(e["analysis"]["target_issue"]): {
            "record_sha256": e["disjoint_tickets"]["record_sha256"],
            "commit": "c",
            "pushed_at": "x",
            "public_before_draw": before_draw,
        }
        for e in entries
    }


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
    rest = frozen["tickets"][1]["numbers"][:10]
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
    assert again == history and again is not history
    later = draw_from(frozen, [2, 8, 5, 5], issue=2026260, date="2026-09-27")
    grown = T.update_history(history, frozen, [first, later], {}, NOW)
    assert [r["issue"] for r in grown["settled"]] == [2026259, 2026260]
    assert len(history["settled"]) == 1
    # The ledger is durable: a later source missing the newest row is not a gap.
    assert T.update_history(grown, frozen, [first], {}, NOW) == grown


def test_update_history_refuses_rewritten_or_foreign_records(frozen):
    history = T.update_history(None, frozen, [draw_from(frozen, [6, 5, 5, 4])], {}, NOW)
    with pytest.raises(ValueError, match="changed; manual audit"):
        T.update_history(history, frozen, [draw_from(frozen, [5, 5, 5, 5])], {}, NOW)
    with pytest.raises(ValueError, match="this freeze"):
        T.update_history({**history, "frozen_sha256": "x"}, frozen, [], {}, NOW)
    with pytest.raises(ValueError, match="timezone"):
        T.update_history(None, frozen, [], {}, datetime(2026, 9, 27))
    early = series(frozen, [[5, 5, 5, 5]], day=1)
    with pytest.raises(ValueError, match="predates"):
        T.update_history(None, frozen, early, {}, NOW)


def test_update_history_refuses_gaps_renumbering_and_a_missing_start(frozen):
    rows = series(frozen, [[5, 5, 5, 5], [6, 4, 5, 5], [4, 6, 5, 5]])
    history = T.update_history(None, frozen, rows[:2], {}, NOW)
    with pytest.raises(ValueError, match="series broken"):
        T.update_history(None, frozen, [rows[0], rows[2]], {}, NOW)
    renumbered = {**rows[1], "issue": 2026261}
    with pytest.raises(ValueError, match="series broken|renumbered"):
        T.update_history(history, frozen, [rows[0], renumbered], {}, NOW)
    with pytest.raises(ValueError, match="2026259 missing"):
        T.update_history(None, frozen, rows[1:], {}, NOW)
    same_day = {**rows[2], "date": rows[1]["date"]}
    with pytest.raises(ValueError, match="series broken"):
        T.update_history(None, frozen, [rows[0], rows[1], same_day], {}, NOW)


def test_year_boundary_is_one_consecutive_series(frozen):
    rows = [
        draw_from(frozen, [5, 5, 5, 5], issue=2026259, date="2026-09-26"),
        draw_from(frozen, [5, 5, 5, 5], issue=2027001, date="2027-01-01"),
    ]
    with pytest.raises(ValueError, match="series broken"):
        T.update_history(None, frozen, rows, {}, NOW)  # 2026260.. missing
    T._check_sequence(
        [
            {"issue": 2026365, "date": "2026-12-31"},
            {"issue": 2027001, "date": "2027-01-01"},
        ]
    )


def test_hand_edited_ledger_record_is_detected(frozen):
    history = T.update_history(None, frozen, [draw_from(frozen, [6, 5, 5, 4])], {}, NOW)
    edited = json.loads(json.dumps(history))
    edited["settled"][0]["tickets"][0]["hits"] = 12
    with pytest.raises(ValueError, match="altered"):
        T.update_history(edited, frozen, [], {}, NOW)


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
        T.score_draw(frozen, d)
        for d in series(frozen, [[8, 4, 4, 4], [5, 5, 5, 5], [3, 9, 4, 4]])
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
    assert pick10["tiers"]["0"]["expected"] == pytest.approx(
        24 * comb(60, 10) / comb(80, 10)
    )
    assert pick10["nominal_without_top"] == pytest.approx(0.289310, abs=1e-6)


def test_head_to_head_rescores_eligible_and_labels_excluded_pairs(frozen):
    a, b = (
        T.score_draw(frozen, d) for d in series(frozen, [[8, 4, 4, 4], [5, 5, 5, 5]])
    )
    entries = [
        high_hit_entry(2026259, "2026-09-26", a["numbers"]),
        high_hit_entry(2026260, "2026-09-27", b["numbers"]),
    ]
    ledger = {
        "entries": entries
        + [
            high_hit_entry(2026261, "2026-09-28", b["numbers"]),  # not settled here
            high_hit_entry(2026258, "2026-09-25", a["numbers"], kind="retrospective"),
            high_hit_entry(
                2026262, "2026-09-29", a["numbers"], target_resolution={"x": 1}
            ),
        ]
    }
    pairs = T.head_to_head([a, b], ledger, checked(entries[:1]))
    assert [(p["issue"], p["status"]) for p in pairs] == [
        (2026259, "public_before_draw"),
        (2026260, "unverified"),
    ]
    actual = set(a["numbers"])
    assert pairs[0]["daily_hits"] == sum(len(actual & set(t)) for t in DAILY)
    assert pairs[0]["fixed_hits"] == 16 and pairs[0]["fixed_any40"] is True
    late = T.head_to_head([a, b], ledger, checked(entries, before_draw=False))
    assert {p["status"] for p in late} == {"public_after_draw"}
    assert not any(p["eligible"] for p in late)
    assert T.head_to_head([a], None) == [] and T.compare([]) == {"n": 0}


def test_head_to_head_rejects_tampered_and_invalid_ledgers(frozen):
    a = T.score_draw(frozen, draw_from(frozen, [8, 4, 4, 4]))
    tampered = high_hit_entry(2026259, "2026-09-26", a["numbers"])
    tampered["disjoint_tickets"]["payload"]["k"] = 4
    with pytest.raises(ValueError, match="hash"):
        T.head_to_head([a], {"entries": [tampered]})
    other = T.score_draw(frozen, draw_from(frozen, [5, 5, 5, 5]))
    mismatch = high_hit_entry(2026259, "2026-09-26", other["numbers"])
    with pytest.raises(ValueError, match="differs"):
        T.head_to_head([a], {"entries": [mismatch]})
    overlapping = [DAILY[0], DAILY[0], DAILY[2]]
    bad = high_hit_entry(2026259, "2026-09-26", a["numbers"], tickets=overlapping)
    (pair,) = T.head_to_head([a], {"entries": [bad]}, checked([bad]))
    assert pair["status"] == "invalid_tickets" and pair["daily_hits"] is None


def test_compare_counts_discordant_pairs():
    pairs = [
        {
            "fixed_any40": f40,
            "daily_any40": d40,
            "fixed_any45": False,
            "daily_any45": False,
            "fixed_hits": fh,
            "daily_hits": dh,
        }
        for f40, d40, fh, dh in [(True, False, 16, 15), (False, True, 14, 17)]
    ]
    result = T.compare(pairs)
    assert (result["any40"]["fixed_only"], result["any40"]["daily_only"]) == (1, 1)
    assert result["any40"]["p"] == pytest.approx(1.0)
    assert result["any45"]["p"] == 1.0
    assert result["hits"]["fixed_mean"] == 15 and result["hits"]["daily_mean"] == 16


def _random_records(frozen, n, seed=0):
    rng = np.random.default_rng(seed)
    draws = []
    for i in range(n):
        numbers = sorted(rng.choice(np.arange(1, 81), 20, replace=False).tolist())
        draws.append({"issue": 2026259 + i, "date": f"d{i:04d}", "numbers": numbers})
    return [T.score_draw(frozen, d) for d in draws]


def test_confirmatory_primary_needs_100_public_pairs(frozen):
    records = _random_records(frozen, T.CONFIRMATORY_N + 5)
    assert T.confirmatory(records[:149], frozen, []) is None
    result = T.confirmatory(records, frozen, [])
    assert result["primary"] is None and len(result["secondary"]) == 10
    assert result["issues"][0] == 2026259 and len(result["issues"]) == 150
    assert all(t["p_holm"] >= t["p"] for t in result["secondary"])
    entries = [
        high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records[:120]
    ]
    pairs = T.head_to_head(records, {"entries": entries}, checked(entries))
    result = T.confirmatory(records, frozen, pairs)
    assert result["n_pairs"] == 120 and len(result["primary"]) == 3
    assert all(0 <= t["p"] <= t["p_holm"] <= 1 for t in result["primary"])


def test_settle_confirmatory_waits_for_checks_then_freezes_once(frozen):
    records = _random_records(frozen, T.CONFIRMATORY_N)
    entries = [
        high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records[:110]
    ]
    ledger = {"entries": entries}
    history = {"settled": records}
    unverified = T.head_to_head(records, ledger, checked(entries[:100]))
    assert T.settle_confirmatory(history, frozen, unverified, ledger, NOW) is None
    pairs = T.head_to_head(records, ledger, checked(entries))
    frozen_result = T.settle_confirmatory(history, frozen, pairs, ledger, NOW)
    assert frozen_result["n_pairs"] == 110 and history["confirmatory"] is frozen_result
    # Once stored it is never recomputed, whatever arrives later.
    assert T.settle_confirmatory(history, frozen, [], ledger, NOW) is frozen_result
    # After the grace period the analysis runs without the unchecked pairs.
    longer = _random_records(frozen, T.CONFIRMATORY_N + CONFIRMATORY_GRACE)
    later = T.head_to_head(longer, {"entries": entries}, checked(entries[:100]))
    result = T.settle_confirmatory({"settled": longer}, frozen, later, ledger, NOW)
    assert result["n_pairs"] == 100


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


class FakeGit:
    """Answers gh/git calls for publication_checks without network or repo."""

    def __init__(self, pushes, commits, contents, ancestry):
        self.pushes, self.commits = pushes, commits
        self.contents, self.ancestry = contents, ancestry

    def __call__(self, cmd, **kwargs):
        if cmd[0] == "gh":
            out = "".join(f"{stamp}\t{head}\n" for stamp, head in self.pushes)
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[1] == "log":
            return subprocess.CompletedProcess(cmd, 0, "\n".join(self.commits), "")
        if cmd[1] == "show":
            commit = cmd[2].split(":")[0]
            return subprocess.CompletedProcess(cmd, 0, self.contents[commit], "")
        commit, head = cmd[3], cmd[4]
        code = 0 if (commit, head) in self.ancestry else 1
        return subprocess.CompletedProcess(cmd, code, "", "")


def test_publication_checks_use_first_carrying_commit_and_first_push(frozen):
    entry = high_hit_entry(2026259, "2026-09-26", [])
    record = entry["disjoint_tickets"]["record_sha256"]
    fake = FakeGit(
        pushes=[("2026-09-26T10:00:00Z", "h1"), ("2026-09-25T21:36:00Z", "h0")],
        commits=["c0", "c1"],
        contents={
            "c0": "{not json",
            "c1": json.dumps({"disjoint_tickets": {"record_sha256": record}}),
        },
        ancestry={("c1", "h1")},
    )
    checks = T.publication_checks(None, {"entries": [entry]}, 2026259, ".", fake)
    assert checks["2026259"]["commit"] == "c1"
    assert checks["2026259"]["pushed_at"] == "2026-09-26T18:00:00+08:00"
    assert checks["2026259"]["public_before_draw"] is True
    late = FakeGit(
        [("2026-09-26T13:31:00Z", "h1")], ["c1"], fake.contents, {("c1", "h1")}
    )
    assert not T.publication_checks(None, {"entries": [entry]}, 2026259, ".", late)[
        "2026259"
    ]["public_before_draw"]
    # Not pushed yet: left unchecked for a later run, and known checks are kept.
    none = FakeGit([], ["c1"], fake.contents, set())
    assert T.publication_checks({"x": 1}, {"entries": [entry]}, 2026259, ".", none) == {
        "x": 1
    }


def test_github_publication_against_a_real_repository(tmp_path):
    from Tools import github_publication as G

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    git("config", "commit.gpgsign", "false")
    path = tmp_path / "f.json"
    commits = []
    for value in ("a", "b", "c"):
        path.write_text(json.dumps({"v": value}))
        git("add", "f.json")
        git("commit", "-q", "-m", value)
        commits.append(git("rev-parse", "HEAD"))
    found = G.first_commit_with(tmp_path, "f.json", lambda d: d["v"] in ("b", "c"))
    assert found == commits[1]
    t = [datetime(2026, 9, 26, h, tzinfo=timezone.utc) for h in (1, 2, 3)]
    pushes = list(zip(t, commits))
    assert G.first_push_containing(tmp_path, commits[1], pushes) == t[1]
    assert G.first_push_containing(tmp_path, commits[2], pushes[:2]) is None


def test_push_log_parses_sorts_and_reports_failure():
    from Tools import github_publication as G

    def ok(cmd, **kwargs):
        out = "2026-09-26T12:59:21Z\tb\n2026-09-26T10:41:26Z\ta\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    assert [head for _, head in G.push_log(".", ok)] == ["a", "b"]

    def down(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503")

    with pytest.raises(RuntimeError, match="503"):
        G.push_log(".", down)


def write_csv(path, draws, top=None):
    header = "issue,date," + ",".join(f"num_{i}" for i in range(1, 21))
    lines = [header + ",extra_3,extra_4"]
    for d in draws:
        winners, amount = (top or {}).get(d["issue"], (0, 0))
        lines.append(
            f"{d['issue']},{d['date']},"
            + ",".join(map(str, d["numbers"]))
            + f",{winners},{amount}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def no_network(cmd, **kwargs):
    raise AssertionError("no GitHub or git call expected")


def test_run_writes_ledger_tracker_and_dated_pages(frozen, tmp_path):
    before = draw_from(frozen, [5, 5, 5, 5], issue=2026258, date="2026-09-25")
    data = tmp_path / "kl8.csv"
    write_csv(data, [before])
    out = tmp_path / "kl8"
    T.run("2026-09-26", data, out, runner=no_network, now=NOW)
    page = (out / "2026-09-26" / T.DAILY_FILE).read_text()
    assert "今天开奖第 **2026259** 期" not in page
    assert "按上一期推算为第 **2026259** 期" in page and "待开奖" in page
    for ticket in frozen["tickets"]:
        assert " ".join(f"{n:02d}" for n in ticket["numbers"]) in page
    assert "尚无已结算" in (out / T.TRACKER_FILE).read_text()

    first, second = series(frozen, [[8, 4, 4, 4], [5, 5, 5, 5]])
    write_csv(data, [before, first, second])
    T.run("2026-09-28", data, out, runner=no_network, now=NOW)
    old = (out / "2026-09-26" / T.DAILY_FILE).read_text()
    assert "## 本期结果：第 2026259 期（2026-09-26）" in old and "|1|8|" in old
    today = (out / "2026-09-28" / T.DAILY_FILE).read_text()
    assert "## 上一期：第 2026260 期（2026-09-27）" in today
    tracker = (out / T.TRACKER_FILE).read_text()
    assert "已结算 2 期" in tracker and "当前 2/150" in tracker
    assert "|2026259|[2026-09-26](2026-09-26/FIXED_TICKETS.md)|8|4|4|4|" in tracker
    for text in (old, today, tracker):
        assert "p =" not in text and "Holm" not in text  # no p-values before 150
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259, 2026260]


def test_run_failure_keeps_ledger_and_shows_banners(frozen, tmp_path):
    data = tmp_path / "kl8.csv"
    rows = series(frozen, [[8, 4, 4, 4], [5, 5, 5, 5]])
    write_csv(data, rows)
    out = tmp_path / "kl8"
    T.run("2026-09-28", data, out, runner=no_network, now=NOW)
    ledger = (out / T.HISTORY_FILE).read_text()
    write_csv(data, [rows[0], {**rows[1], "numbers": rows[0]["numbers"]}])
    with pytest.raises(ValueError, match="changed"):
        T.run("2026-09-29", data, out, runner=no_network, now=NOW)
    assert (out / T.HISTORY_FILE).read_text() == ledger
    assert "固定票结算失败" in (out / "2026-09-29" / T.DAILY_FILE).read_text()
    tracker = (out / T.TRACKER_FILE).read_text()
    assert tracker.count("> ⚠️ 固定票结算失败") == 1
    with pytest.raises(ValueError):
        T.run("2026-09-29", data, out, runner=no_network, now=NOW)
    assert (out / T.TRACKER_FILE).read_text().count("> ⚠️") == 1
    assert "manual" in render_failure("2026-09-29", "manual audit")


def test_run_settles_fixed_tickets_even_when_the_e148_ledger_is_broken(
    frozen, tmp_path
):
    data = tmp_path / "kl8.csv"
    draw = draw_from(frozen, [8, 4, 4, 4])
    write_csv(data, [draw])
    out = tmp_path / "kl8"
    out.mkdir()
    entry = high_hit_entry(2026259, "2026-09-26", draw["numbers"])
    entry["disjoint_tickets"]["payload"]["k"] = 9  # breaks its hash
    (out / T.HIGH_HIT_HISTORY).write_text(json.dumps({"entries": [entry]}))
    checks = {"2026259": {"record_sha256": "x", "public_before_draw": True}}
    (out / T.HISTORY_FILE).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "frozen_sha256": frozen["payload_sha256"],
                "settled": [],
                "publication_checks": checks,
            }
        )
    )
    with pytest.raises(RuntimeError, match="E148 同期对比暂停"):
        T.run("2026-09-27", data, out, runner=no_network, now=NOW)
    saved = json.loads((out / T.HISTORY_FILE).read_text())
    assert [r["issue"] for r in saved["settled"]] == [2026259]
    assert "E148 同期对比暂停" in (out / T.TRACKER_FILE).read_text()


def test_tracker_renders_frozen_confirmatory_and_audit_flag(frozen, tmp_path):
    records = _random_records(frozen, T.CONFIRMATORY_N)
    for i, record in enumerate(records):
        record["date"] = f"2026-{9 + i // 28:02d}-{1 + i % 28:02d}"
    record = records[-1]
    record["pick10"][0] = {
        **record["pick10"][0],
        "hits": 10,
        "prize": 5_000_000,
        "top_prize_source": "nominal_cap_needs_audit",
    }
    history = {"settled": records}
    tests = T.settle_confirmatory(history, frozen, [], None, NOW)
    T.write_reports(
        tmp_path, frozen, history, [], tests, "2026-09-26", (2026259, False), None
    )
    tracker = (tmp_path / T.TRACKER_FILE).read_text()
    assert (
        "**主检验：未检验**" in tracker and "次要：四张固定票上的开奖均匀性" in tracker
    )
    assert "Holm p" in tracker and "于 2026-09-27T06:00:00+08:00 计算并冻结" in tracker
    assert "需人工核对" in tracker
