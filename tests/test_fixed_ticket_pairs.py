"""E150 pairing with the E148 daily tickets and GitHub push verification."""

from datetime import datetime, timezone
import json
import subprocess

import pytest

from e150_helpers import (
    DAILY,
    FROZEN,
    checked,
    draw_from,
    high_hit_entry,
    random_records,
    series,
)
from Tools import fixed_ticket_pairs as P
from Tools import github_publication as G
from Tools.fixed_ticket_tracker import score_draw
from Tools.fixed_tickets import CONFIRMATORY_GRACE, CONFIRMATORY_N, ZONE

NOW = datetime(2026, 9, 27, 6, 0, tzinfo=ZONE)
REL = "Forecasted/kl8"


def records_for(rows):
    return [score_draw(FROZEN, draw) for draw in series(rows)]


def daily_file(entry):
    return json.dumps({"disjoint_tickets": entry["disjoint_tickets"]})


def path_for(day):
    return f"{REL}/{day}/high_hit_40_45.json"


class FakeGit:
    """Answers the gh and git calls of publication_checks from fixed tables."""

    def __init__(self, pushes=(), files=None, ancestry=(), gh_error=None):
        self.pushes, self.files = list(pushes), files or {}
        self.ancestry, self.gh_error = set(ancestry), gh_error
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "gh":
            if self.gh_error:
                return subprocess.CompletedProcess(cmd, 1, "", self.gh_error)
            out = "".join(f"{stamp}\t{head}\n" for stamp, head in self.pushes)
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[1] == "log":
            commits = [commit for commit, _ in self.files.get(cmd[-1], [])]
            return subprocess.CompletedProcess(cmd, 0, "\n".join(commits), "")
        if cmd[1] == "show":
            commit, path = cmd[2].split(":", 1)
            content = dict(self.files.get(path, [])).get(commit)
            code = 0 if content is not None else 128
            return subprocess.CompletedProcess(cmd, code, content or "", "")
        code = 0 if (cmd[3], cmd[4]) in self.ancestry else 1
        return subprocess.CompletedProcess(cmd, code, "", "")


def test_head_to_head_rescores_and_labels_every_settled_draw():
    a, b, c = records_for([[8, 4, 4, 4], [5, 5, 5, 5], [4, 4, 4, 8]])
    entries = [
        high_hit_entry(a["issue"], a["date"], a["numbers"]),
        high_hit_entry(b["issue"], b["date"], b["numbers"]),
        high_hit_entry(c["issue"], c["date"]),  # not settled yet
        high_hit_entry(2026258, "2026-09-25", a["numbers"]),  # before the freeze
    ]
    pairs = P.head_to_head([a, b, c], {"entries": entries}, checked(entries[:1]))
    assert [(p["issue"], p["status"]) for p in pairs] == [
        (a["issue"], "pushed_before_draw"),
        (b["issue"], "unverified"),
        (c["issue"], "unsettled"),
    ]
    assert [p["eligible"] for p in pairs] == [True, False, False]
    actual = set(a["numbers"])
    assert pairs[0]["daily_hits"] == sum(len(actual & set(t)) for t in DAILY)
    assert pairs[0]["fixed_hits"] == 16 and pairs[0]["fixed_any40"] is True
    late = P.head_to_head(
        [a], {"entries": entries[:1]}, checked(entries[:1], before_draw=False)
    )
    assert late[0]["status"] == "pushed_after_draw" and not late[0]["eligible"]
    assert [p["status"] for p in P.head_to_head([a], None)] == ["missing"]
    retro = high_hit_entry(a["issue"], a["date"], a["numbers"], kind="retrospective")
    (pair,) = P.head_to_head([a], {"entries": [retro]}, checked([retro]))
    assert pair["status"] == "not_predraw_record"


def test_off_date_entries_are_ignored_and_a_double_settlement_raises():
    (a,) = records_for([[8, 4, 4, 4]])
    off = high_hit_entry(
        a["issue"],
        "2026-09-25",
        tickets=[DAILY[1], DAILY[2], DAILY[0]],
        target_resolution={"status": "invalid_target_date"},
    )
    valid = high_hit_entry(a["issue"], a["date"], a["numbers"])
    (pair,) = P.head_to_head([a], {"entries": [off, valid]}, checked([valid]))
    assert pair["status"] == "pushed_before_draw"
    twice = high_hit_entry(a["issue"], "2026-09-25", a["numbers"])
    with pytest.raises(ValueError, match="twice"):
        P.head_to_head([a], {"entries": [valid, twice]})


def test_head_to_head_rejects_tampered_mismatched_and_malformed_ledgers():
    (a,) = records_for([[8, 4, 4, 4]])
    tampered = high_hit_entry(a["issue"], a["date"], a["numbers"])
    tampered["disjoint_tickets"]["payload"]["k"] = 4
    with pytest.raises(ValueError, match="hash"):
        P.head_to_head([a], {"entries": [tampered]})
    other = score_draw(FROZEN, draw_from([5, 5, 5, 5]))
    mismatch = high_hit_entry(a["issue"], a["date"], other["numbers"])
    with pytest.raises(ValueError, match="differs"):
        P.head_to_head([a], {"entries": [mismatch]})
    for ledger in ({"entries": [{"analysis": None}]}, {"entries": "x"}, []):
        with pytest.raises(ValueError, match="malformed"):
            P.head_to_head([a], ledger)
    overlapping = high_hit_entry(
        a["issue"], a["date"], a["numbers"], tickets=[DAILY[0], DAILY[0], DAILY[2]]
    )
    (pair,) = P.head_to_head([a], {"entries": [overlapping]}, checked([overlapping]))
    assert pair["status"] == "invalid_tickets" and pair["daily_hits"] is None


def test_publication_checks_use_the_first_verified_commit_and_its_first_push():
    entry = high_hit_entry(2026259, "2026-09-26")
    record = entry["disjoint_tickets"]["record_sha256"]
    # Carries the hash string but not the tickets that hash to it.
    forged = dict(entry["disjoint_tickets"], payload={"k": 3, "tickets": []})
    files = {
        path_for("2026-09-26"): [
            ("c0", "{not json"),
            ("cf", json.dumps({"disjoint_tickets": forged})),
            ("c1", daily_file(entry)),
        ]
    }
    git = FakeGit(
        pushes=[("2026-09-26T10:00:00Z", "h1"), ("2026-09-25T21:36:00Z", "h0")],
        files=files,
        ancestry={("c1", "h1"), ("cf", "h0")},
    )
    checks = P.publication_checks(None, {"entries": [entry]}, 2026259, ".", REL, git)
    assert checks[record]["commit"] == "c1"
    assert checks[record]["pushed_at"] == "2026-09-26T18:00:00+08:00"
    assert checks[record]["pushed_before_draw"] is True
    late = FakeGit([("2026-09-26T13:31:00Z", "h1")], files, {("c1", "h1")})
    checks = P.publication_checks(None, {"entries": [entry]}, 2026259, ".", REL, late)
    assert checks[record]["pushed_before_draw"] is False


def test_publication_checks_cache_migrate_and_fail_loudly():
    entry = high_hit_entry(2026259, "2026-09-26")
    record = entry["disjoint_tickets"]["record_sha256"]
    ledger = {"entries": [entry]}
    known = checked([entry])
    idle = FakeGit()
    assert P.publication_checks(known, ledger, 2026259, ".", REL, idle) == known
    assert idle.calls == []  # nothing pending: no GitHub call
    # An old issue-keyed check is dropped and rechecked; unpushed stays pending.
    old = {"2026259": {"record_sha256": record, "public_before_draw": True}}
    unpushed = FakeGit(files={path_for("2026-09-26"): [("c1", daily_file(entry))]})
    assert P.publication_checks(old, ledger, 2026259, ".", REL, unpushed) == {}
    with pytest.raises(RuntimeError, match="outside the repository"):
        P.publication_checks(None, ledger, 2026259, ".", None, idle)
    with pytest.raises(RuntimeError, match="401"):
        P.publication_checks(None, ledger, 2026259, ".", REL, FakeGit(gh_error="401"))
    # Malformed rows are skipped here; head_to_head reports them.
    malformed = {"entries": [{"analysis": None}, "x", {"analysis": {}}]}
    assert P.publication_checks(None, malformed, 2026259, ".", None, idle) == {}
    assert P.publication_checks(None, None, 2026259, ".", None, idle) == {}


def test_a_pushed_commit_missing_from_the_push_log_is_an_error():
    # e.g. an empty log after a branch rename: must not read as "not pushed".
    entry = high_hit_entry(2026259, "2026-09-26")
    files = {path_for("2026-09-26"): [("c1", daily_file(entry))]}
    empty_log = FakeGit(files=files, ancestry={("c1", "origin/main")})
    with pytest.raises(RuntimeError, match="lacks c1"):
        P.publication_checks(None, {"entries": [entry]}, 2026259, ".", REL, empty_log)
    local_only = FakeGit(files=files)  # committed, not yet pushed: retry later
    assert (
        P.publication_checks(None, {"entries": [entry]}, 2026259, ".", REL, local_only)
        == {}
    )


def test_checks_are_per_record_so_an_off_date_entry_cannot_block_the_real_one():
    off = high_hit_entry(2026264, "2026-10-01")  # holiday: issue drawn on 10-05
    real = high_hit_entry(2026264, "2026-10-05")
    files = {
        path_for("2026-10-01"): [("c1", daily_file(off))],
        path_for("2026-10-05"): [("c5", daily_file(real))],
    }
    git = FakeGit(
        pushes=[("2026-09-30T21:40:00Z", "h1"), ("2026-10-04T21:40:00Z", "h5")],
        files=files,
        ancestry={("c1", "h1"), ("c1", "h5"), ("c5", "h5")},
    )
    first = P.publication_checks(None, {"entries": [off]}, 2026259, ".", REL, git)
    both = P.publication_checks(first, {"entries": [off, real]}, 2026259, ".", REL, git)
    assert set(both) == {
        off["disjoint_tickets"]["record_sha256"],
        real["disjoint_tickets"]["record_sha256"],
    }
    assert both[real["disjoint_tickets"]["record_sha256"]]["pushed_before_draw"]


def test_settle_confirmatory_waits_freezes_once_and_never_on_a_failed_push_log():
    records = random_records(CONFIRMATORY_N)
    entries = [
        high_hit_entry(r["issue"], r["date"], r["numbers"]) for r in records[:110]
    ]
    ledger = {"entries": entries}
    history = {"settled": records}
    waiting = P.head_to_head(records, ledger, checked(entries[:100]))
    assert P.settle_confirmatory(history, FROZEN, waiting, NOW, True) is None
    pairs = P.head_to_head(records, ledger, checked(entries))
    assert P.settle_confirmatory(history, FROZEN, pairs, NOW, False) is None
    result = P.settle_confirmatory(history, FROZEN, pairs, NOW, True)
    assert result["n_pairs"] == 110 and history["confirmatory"] is result
    assert result["computed_at"] == NOW.isoformat()
    # Frozen: never recomputed, whatever arrives later.
    assert P.settle_confirmatory(history, FROZEN, [], NOW, False) is result
    longer = random_records(CONFIRMATORY_N + CONFIRMATORY_GRACE)
    late = P.head_to_head(longer, ledger, checked(entries[:100]))
    grace = {"settled": longer}
    assert P.settle_confirmatory(grace, FROZEN, late, NOW, False) is None
    assert P.settle_confirmatory(grace, FROZEN, late, NOW, True)["n_pairs"] == 100
    moved = {"settled": longer[1:], "confirmatory": result}
    with pytest.raises(ValueError, match="window changed"):
        P.settle_confirmatory(moved, FROZEN, [], NOW, True)


def test_github_publication_against_a_real_repository(tmp_path):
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
    assert G.first_commit_with(tmp_path, "f.json", lambda d: d["missing"]) is None
    stamps = [datetime(2026, 9, 26, h, tzinfo=timezone.utc) for h in (1, 2, 3)]
    pushes = list(zip(stamps, commits))
    assert G.first_push_containing(tmp_path, commits[1], pushes) == stamps[1]
    assert G.first_push_containing(tmp_path, commits[2], pushes[:2]) is None
    unknown = [(stamps[0], "0" * 40)] + pushes  # e.g. a head force-pushed away
    assert G.first_push_containing(tmp_path, commits[0], unknown) == stamps[0]
    assert not G.on_remote_main(tmp_path, commits[0])  # no origin/main yet
    git("update-ref", "refs/remotes/origin/main", commits[1])
    assert G.on_remote_main(tmp_path, commits[0])
    assert not G.on_remote_main(tmp_path, commits[2])


def test_push_log_and_git_failures_raise_instead_of_reading_as_unpushed():
    def reply(out, code=0, err=""):
        return lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, code, out, err)

    log = reply("2026-09-26T12:59:21Z\tb\n2026-09-26T10:41:26Z\ta\n")
    assert [head for _, head in G.push_log(".", log)] == ["a", "b"]
    with pytest.raises(RuntimeError, match="503"):
        G.push_log(".", reply("", 1, "HTTP 503"))
    with pytest.raises(RuntimeError, match="unreadable"):
        G.push_log(".", reply("garbage without a tab\n"))
    with pytest.raises(RuntimeError, match="git log failed"):
        G.first_commit_with(".", "x.json", lambda saved: True, reply("", 128, "no"))
