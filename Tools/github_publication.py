#!/usr/bin/env python3
"""When did a committed record first reach GitHub?

Commit times come from the local clock, so they prove nothing about timing.
GitHub's repository activity log records when each push reached the server
(for this private repository a third-party timestamp, not publication); a
record reached GitHub with the first push to main whose head contains the
first commit carrying it.
"""

from __future__ import annotations

from datetime import datetime
import json
import subprocess

ACTIVITY = (
    "repos/{owner}/{repo}/activity?ref=refs/heads/main&activity_type=push&per_page=100"
)


def _git(root, run, *args):
    return run(["git", *args], cwd=root, capture_output=True, text=True, timeout=60)


def push_log(root, run=subprocess.run):
    """(server time, head sha) of every push to main, oldest first."""
    result = run(
        [
            "gh",
            "api",
            "--paginate",
            ACTIVITY,
            "--jq",
            ".[] | [.timestamp, .after] | @tsv",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"GitHub activity unavailable: {result.stderr.strip()[:200]}"
        )
    pushes = []
    for line in result.stdout.splitlines():
        try:
            stamp, head = line.split("\t")
            pushes.append((datetime.fromisoformat(stamp.replace("Z", "+00:00")), head))
        except ValueError as exc:
            raise RuntimeError(
                f"unreadable GitHub activity line {line[:80]!r}"
            ) from exc
    return sorted(pushes)


def first_commit_with(root, path, matches, run=subprocess.run):
    """Oldest commit whose version of a JSON file satisfies matches(parsed)."""
    log = _git(root, run, "log", "--reverse", "--format=%H", "--", path)
    if log.returncode != 0:
        raise RuntimeError(f"git log failed for {path}: {log.stderr.strip()[:200]}")
    for commit in log.stdout.split():
        shown = _git(root, run, "show", f"{commit}:{path}")
        if shown.returncode != 0:  # e.g. the commit deleted the file
            continue
        try:
            if matches(json.loads(shown.stdout)):
                return commit
        except (ValueError, TypeError, AttributeError, KeyError):
            continue
    return None


def on_remote_main(root, commit, run=subprocess.run):
    """Is commit already on the local copy of origin/main, i.e. pushed?

    Git moves origin/main on every push and fetch; a missing ref reads as no.
    """
    result = _git(root, run, "merge-base", "--is-ancestor", commit, "origin/main")
    return result.returncode == 0


def first_push_containing(root, commit, pushes, run=subprocess.run):
    """Server time of the first push whose head has commit as an ancestor.

    A head missing locally (e.g. force-pushed away) counts as not containing it.
    """
    for stamp, head in pushes:
        if _git(root, run, "merge-base", "--is-ancestor", commit, head).returncode == 0:
            return stamp
    return None
