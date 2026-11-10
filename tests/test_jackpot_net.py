"""Tools/jackpot_net.py — daily page for the frozen E155 layered pick-10 net."""

from __future__ import annotations

import importlib.util
import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import jackpot_net as jn  # noqa: E402


def _exp(name: str, folder: str):
    path = ROOT / "experiments" / folder / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def net():
    return jn.load_net()


# ───────────────────────────── frozen tickets ─────────────────────────────


def test_load_net_checks_the_pinned_hash(net, tmp_path):
    assert net["sha256"] == jn.FROZEN_SHA256
    assert len(net["layers"]) == 8 and net["target_issues"] == [2026300, 2026329]
    tampered = dict(net)
    tampered["layers"] = [[list(t) for t in layer] for layer in net["layers"]]
    tampered["layers"][0][0][0] = 2  # swap one number
    bad = tmp_path / "layers_frozen.json"
    bad.write_text(json.dumps(tampered, ensure_ascii=False))
    with pytest.raises(ValueError, match="frozen"):
        jn.load_net(bad)


# ───────────────────────────── exact odds ─────────────────────────────


def test_single_ticket_law():
    pmf = jn.ticket_pmf()
    assert sum(pmf.values()) == 1
    assert pmf[10] == Fraction(comb(70, 10), comb(80, 20))
    assert float(1 / pmf[10]) == pytest.approx(8_911_711.18, abs=0.01)
    assert sum(h * p for h, p in pmf.items()) == Fraction(5, 2)
    assert float(jn.tail(7)) == pytest.approx(0.0017529, abs=1e-6)


def test_layer_odds_match_the_experiment_closed_form():
    layers = _exp("layers", "e155_ceiling_net")
    for k in range(1, 9):
        assert jn.p_draw(k) == layers.p_draw(k)
    assert round(float(1 / jn.p_draw(1))) == 1_113_964
    assert round(1 / jn.p_within(jn.p_draw(1), 30)) == 37_133
    assert round(1 / jn.p_within(jn.p_draw(3), 10)) == 37_133  # same 240 tickets
    with pytest.raises(ValueError):
        jn.p_draw(9)


def test_layer_odds_against_inclusion_exclusion_on_the_frozen_tickets(net):
    """Independent of the closed form: count draws containing each ticket,
    each pair, each triple, straight from the frozen numbers."""
    from itertools import combinations

    for k in (1, 2):
        tickets = [frozenset(t) for layer in net["layers"][:k] for t in layer]
        covered = len(tickets) * comb(70, 10)
        for a, b in combinations(tickets, 2):
            union = len(a | b)
            if union <= 20:
                covered -= comb(80 - union, 20 - union)
        assert all(len(a | b | c) > 20 for a, b, c in combinations(tickets, 3))
        assert jn.p_draw(k) == Fraction(covered, comb(80, 20))


def test_best_ticket_of_one_layer_matches_e152_exact_law():
    exact = _exp("exact", "e152_audit_net")
    assert jn.best_ticket_pmf() == exact.max_hits_distribution()
    mean = float(sum(h * p for h, p in jn.best_ticket_pmf().items()))
    assert mean == pytest.approx(4.54, abs=0.005)


def test_nominal_return_rate_splits_into_jackpot_and_the_rest():
    total, without_jackpot = jn.nominal_return_rates()
    assert total == pytest.approx(0.5698, abs=1e-4)
    assert without_jackpot == pytest.approx(0.2893, abs=1e-4)


# ───────────────────────────── scoring ─────────────────────────────


def test_every_layer_scores_exactly_20_hits_on_any_draw(net):
    rng = np.random.default_rng(0)
    for _ in range(50):
        drawn = set((rng.permutation(80)[:20] + 1).tolist())
        hits = jn.score_draw(net["layers"], drawn)
        assert len(hits) == 8 and all(len(layer) == 8 for layer in hits)
        assert all(sum(layer) == 20 for layer in hits)  # identity, not a result
        assert all(0 <= h <= 10 for layer in hits for h in layer)


def test_null_best_ticket_simulation_agrees_with_the_exact_one_layer_law(net):
    sim = jn.null_best_ticket(net["layers"], n_layers=1, n_sim=120_000, seed=7)
    exact = jn.best_ticket_pmf()
    for h in (3, 4, 5, 6):
        assert sim["pmf"][h] == pytest.approx(float(exact[h]), abs=0.006)
    assert sim["mean"] == pytest.approx(4.54, abs=0.01)
    more = jn.null_best_ticket(net["layers"], n_layers=8, n_sim=60_000, seed=7)
    assert more["mean"] > sim["mean"]  # 64 tickets: the best one is higher


def _write_draws(path: Path, rows: list[tuple[int, str, list[int]]]) -> None:
    head = "issue,date," + ",".join(f"num_{i}" for i in range(1, 21))
    lines = [head]
    for issue, date, nums in rows:
        lines.append(f"{issue},{date}," + ",".join(f"{n:02d}" for n in sorted(nums)))
    path.write_text("\n".join(lines) + "\n")


def test_load_draws_keeps_only_target_issues_before_the_report_date(tmp_path):
    csv = tmp_path / "kl8.csv"
    base = list(range(1, 21))
    _write_draws(
        csv,
        [
            (2026299, "2026-11-09", base),
            (2026300, "2026-11-10", base),
            (2026301, "2026-11-11", base),
            (2026302, "2026-11-12", base),
        ],
    )
    got = jn.load_draws(csv, first_issue=2026300, before_date="2026-11-12")
    assert [d.issue for d in got] == [2026300, 2026301]
    assert jn.load_draws(csv, first_issue=2026300, before_date="2026-11-10") == []
    # the frozen window has an end: later draws are not scored
    capped = jn.load_draws(
        csv, first_issue=2026300, before_date="2026-12-31", last_issue=2026301
    )
    assert [d.issue for d in capped] == [2026300, 2026301]


def test_bad_rows_are_reported_with_their_issue(tmp_path):
    csv = tmp_path / "kl8.csv"
    _write_draws(csv, [(2026300, "2026-11-10", list(range(1, 21)))])
    with open(csv, "a") as fh:  # 19 distinct numbers: 20 repeated
        fh.write(
            "2026301,2026-11-11,"
            + ",".join(["20"] + [f"{n:02d}" for n in range(2, 21)])
            + "\n"
        )
    with pytest.raises(ValueError, match="2026301"):
        jn.load_draws(csv, first_issue=2026300, before_date="2026-12-01")


def test_summary_counts_a_jackpot_only_for_the_layers_played(net):
    ticket = net["layers"][3][2]  # a ticket of layer 3
    others = [n for n in range(1, 81) if n not in ticket][:10]
    draw = jn.Draw(2026300, "2026-11-10", frozenset(ticket) | frozenset(others))
    summary = jn.summarize(net, [draw])
    by_k = {row["layers"]: row for row in summary["by_layers"]}
    assert by_k[1]["jackpots"] == 0 and by_k[2]["jackpots"] == 0
    assert by_k[4]["jackpots"] == 1 and by_k[8]["jackpots"] == 1
    assert by_k[4]["prize"] >= 5_000_000
    assert by_k[1]["tickets"] == 8 and by_k[8]["tickets"] == 64
    assert by_k[8]["cost"] == 128
    assert sum(by_k[8]["histogram"]) == 64
    assert summary["draws"] == 1
    assert summary["per_draw"][0]["best_by_layer"][3] == 10


# ───────────────────────────── report ─────────────────────────────


def test_report_before_the_first_target_draw(net):
    md = jn.render("2026-11-10", net, jn.summarize(net, []))
    assert "3ba51a26" in md and "2026300" in md
    assert "尚无已开奖的目标期" in md
    assert "1/37,133" in md and "1/4,642" in md
    assert "57.0%" in md and "28.9%" in md  # return rate with / without jackpot
    for layer in net["layers"]:
        for t in layer:
            assert " ".join(f"{v:02d}" for v in t) in md


def test_report_states_what_uniform_draws_produce(net):
    md = jn.render("2026-11-10", net, jn.summarize(net, []))
    # 240 ticket-draws of one layer: 0.42 tickets with >= 7 hits expected
    row = next(line for line in md.splitlines() if line.startswith("| 前 1 层 | 240 |"))
    assert "0.4207" in row
    row8 = next(
        line for line in md.splitlines() if line.startswith("| 前 8 层 | 1,920 |")
    )
    assert "3.365" in row8 and "0.0002154" in row8  # >=7 count and 10/10 count


def test_report_never_promises_an_edge(net):
    md = jn.render("2026-11-10", net, jn.summarize(net, []))
    for banned in ("稳定命中", "必中", "提高命中率", "SOTA", "edge 已证实"):
        assert banned not in md
    assert "任何划分" in md and "恒等式" in md


def test_main_writes_report_and_json(tmp_path, net):
    csv = tmp_path / "kl8.csv"
    rng = np.random.default_rng(3)
    rows = [(2026299, "2026-11-09", (rng.permutation(80)[:20] + 1).tolist())]
    rows += [
        (2026300 + i, f"2026-11-{10 + i:02d}", (rng.permutation(80)[:20] + 1).tolist())
        for i in range(3)
    ]
    _write_draws(csv, rows)
    out = tmp_path / "Forecasted"
    code = jn.main(
        ["--date", "2026-11-13", "--data", str(csv), "--forecast-dir", str(out)]
    )
    assert code == 0
    md = (out / "2026-11-13" / "JACKPOT_NET.md").read_text()
    data = json.loads((out / "2026-11-13" / "jackpot_net.json").read_text())
    assert data["draws"] == 3 and data["sha256"] == jn.FROZEN_SHA256
    assert data["draws_after_window"] == 0
    assert "2026302" in md and "尚无已开奖的目标期" not in md
    # running again for the same date overwrites, nothing accumulates
    jn.main(["--date", "2026-11-13", "--data", str(csv), "--forecast-dir", str(out)])
    assert (out / "2026-11-13" / "JACKPOT_NET.md").read_text() == md
    # every scored draw: each layer's eight tickets total 20 hits
    assert all(sum(layer) == 20 for d in data["per_draw"] for layer in d["hits"])


def test_draws_after_the_frozen_window_are_counted_but_not_scored(tmp_path, net):
    first, last = net["target_issues"]
    csv = tmp_path / "kl8.csv"
    rng = np.random.default_rng(9)
    rows = [
        (issue, f"2027-01-{i + 1:02d}", (rng.permutation(80)[:20] + 1).tolist())
        for i, issue in enumerate((last - 1, last, last + 1, last + 2))
    ]
    _write_draws(csv, rows)
    out = tmp_path / "F"
    jn.main(["--date", "2027-02-01", "--data", str(csv), "--forecast-dir", str(out)])
    data = json.loads((out / "2027-02-01" / "jackpot_net.json").read_text())
    assert data["draws"] == 2 and data["draws_after_window"] == 2
    md = (out / "2027-02-01" / "JACKPOT_NET.md").read_text()
    assert str(last + 1) not in md
    assert "窗口之后又开了 2 期" in md


# ───────────────────────────── the optimal ten (E156) ─────────────────────────────


@pytest.fixture(scope="module")
def ten():
    return jn.load_ten()


def test_load_ten_checks_the_pinned_hash(ten, tmp_path):
    assert ten["sha256"] == jn.TEN_SHA256
    assert len(ten["tickets"]) == 10 and len(ten["extension"]) == 6
    tampered = json.loads(json.dumps(ten))
    tampered["tickets"]["A1"][0] += 1
    bad = tmp_path / "tickets_frozen.json"
    bad.write_text(json.dumps(tampered, ensure_ascii=False))
    with pytest.raises(ValueError, match="frozen"):
        jn.load_ten(bad)


def test_exact_chance_of_any_ticket_set(net, ten):
    base = list(ten["tickets"].values())
    extra = list(ten["extension"].values())
    # the ten: 1245 draws lost to overlap, the least possible
    assert jn.p_any(base) == Fraction(10 * comb(70, 10) - 1245, comb(80, 20))
    assert round(float(1 / jn.p_any(base))) == 891_171
    assert jn.p_any(base + extra) == Fraction(16 * comb(70, 10) - 4920, comb(80, 20))
    # the general count agrees with the closed form used for the layers
    for k in (1, 2):
        tickets = [t for layer in net["layers"][:k] for t in layer]
        assert jn.p_any(tickets) == jn.p_draw(k)
    # two identical tickets are one ticket
    assert jn.p_any([base[0], base[0]]) == jn.ticket_pmf()[10]


def test_ten_summary_scores_only_the_ten(ten):
    ticket = ten["tickets"]["B3"]
    others = [n for n in range(1, 81) if n not in ticket][:10]
    draw = jn.Draw(2026300, "2026-11-10", frozenset(ticket) | frozenset(others))
    summary = jn.summarize_ten(ten, [draw])
    assert summary["draws"] == 1 and summary["tickets"] == 10
    assert summary["jackpots"] == 1 and summary["prize"] >= 5_000_000
    assert summary["cost"] == 20
    assert summary["per_draw"][0]["hits"]["B3"] == 10
    assert sum(summary["histogram"]) == 10
    empty = jn.summarize_ten(ten, [])
    assert empty["draws"] == 0 and empty["best_mean"] is None


def test_report_shows_the_ten_with_their_exact_odds(net, ten):
    md = jn.render(
        "2026-11-10", net, jn.summarize(net, []), ten, jn.summarize_ten(ten, [])
    )
    assert "77ae2c3b" in md
    for name, t in ten["tickets"].items():
        assert f"{name}  " + " ".join(f"{v:02d}" for v in t) in md
    for name, t in ten["extension"].items():
        assert f"{name}  " + " ".join(f"{v:02d}" for v in t) in md
    assert "1/891,171" in md and "1/29,706" in md
    assert "1/556,982" in md  # sixteen tickets
    assert "1,245" in md  # draws lost to overlap
    assert "931,074" in md  # the 11-number system bet it beats
    # says plainly that the gain over any ten tickets is negligible
    assert "第 7 位" in md or "千万分之" in md
    for banned in ("稳定命中", "必中", "提高命中率", "SOTA"):
        assert banned not in md


def test_report_without_the_ten_still_renders(net):
    md = jn.render("2026-11-10", net, jn.summarize(net, []))
    assert "最优 10 注" not in md and "读这页时要记住的" in md


def test_main_writes_the_ten_into_the_json(tmp_path, ten):
    csv = tmp_path / "kl8.csv"
    rng = np.random.default_rng(4)
    rows = [
        (2026300 + i, f"2026-11-{10 + i:02d}", (rng.permutation(80)[:20] + 1).tolist())
        for i in range(2)
    ]
    _write_draws(csv, rows)
    out = tmp_path / "F"
    assert (
        jn.main(
            ["--date", "2026-11-12", "--data", str(csv), "--forecast-dir", str(out)]
        )
        == 0
    )
    data = json.loads((out / "2026-11-12" / "jackpot_net.json").read_text())
    assert data["ten"]["sha256"] == jn.TEN_SHA256
    assert data["ten"]["draws"] == 2 and data["ten"]["tickets"] == 10
    md = (out / "2026-11-12" / "JACKPOT_NET.md").read_text()
    assert "最优 10 注" in md


def test_altered_ten_file_keeps_the_layer_page_and_fails_loudly(
    tmp_path, ten, monkeypatch
):
    bad = tmp_path / "tickets_frozen.json"
    tampered = json.loads(json.dumps(ten))
    tampered["tickets"]["B5"][-1] = 80
    bad.write_text(json.dumps(tampered, ensure_ascii=False))
    monkeypatch.setattr(jn, "TEN_PATH", bad)
    monkeypatch.setattr(
        jn,
        "load_ten",
        lambda path=bad: jn._load_frozen(path, jn.TEN_SHA256, "E156 ten tickets"),
    )
    csv = tmp_path / "kl8.csv"
    _write_draws(csv, [(2026299, "2026-11-09", list(range(1, 21)))])
    out = tmp_path / "F"
    code = jn.main(
        ["--date", "2026-11-10", "--data", str(csv), "--forecast-dir", str(out)]
    )
    assert code == 1
    md = (out / "2026-11-10" / "JACKPOT_NET.md").read_text()
    assert "选十分层网" in md and "最优 10 注" not in md
    assert (
        json.loads((out / "2026-11-10" / "jackpot_net.json").read_text())["ten"] is None
    )
