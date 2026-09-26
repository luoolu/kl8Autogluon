"""E150 fixed KL8 tickets: frozen partition, integrity and exact odds."""

import json

import pytest
from scipy.stats import hypergeom

from Tools import fixed_tickets as ft


def test_generator_is_deterministic_partition_ordered_by_smallest_number():
    tickets = ft.generate_tickets()
    assert tickets == ft.generate_tickets()
    assert sorted(n for ticket in tickets for n in ticket) == list(range(1, 81))
    assert [len(ticket) for ticket in tickets] == [20] * 4
    assert [ticket[0] for ticket in tickets] == [1, 2, 3, 4]


def test_each_ticket_is_spread_without_consecutive_numbers_and_balanced():
    for ticket in ft.generate_tickets():
        assert sorted((n - 1) // 4 for n in ticket) == list(range(20))
        assert all(b - a >= 2 for a, b in zip(ticket, ticket[1:]))
        assert sum(n % 2 for n in ticket) == 10


def test_pick10_halves_take_alternate_blocks():
    for ticket in ft.generate_tickets():
        first, second = ft.pick10_halves(ticket)
        assert sorted(first + second) == ticket
        assert len(first) == len(second) == 10
        assert all((n - 1) // 4 % 2 == 0 for n in first)
        assert 4 <= sum(n % 2 for n in first) <= 6


def test_seed_drives_the_numbers():
    assert ft.generate_tickets("another seed") != ft.generate_tickets()


def test_exact_odds_match_hypergeometric_and_disjoint_dp():
    odds = ft.exact_odds(ft.generate_tickets())
    for key, threshold in (("p_ge8", 8), ("p_ge9", 9), ("p_ge10", 10)):
        assert odds["ticket"][key] == pytest.approx(
            hypergeom.sf(threshold - 1, 80, 20, 20), rel=1e-12
        )
    assert odds["any_of_first"]["3"]["p_ge8"] == pytest.approx(0.211019, abs=1e-6)
    assert odds["any_of_first"]["4"]["p_ge8"] == pytest.approx(0.280266, abs=1e-6)
    assert odds["pick10"]["p10"] == pytest.approx(1 / 8911711.176470587, rel=1e-12)
    assert sum(odds["pick10"]["p_hits"].values()) == pytest.approx(1.0, abs=1e-15)
    assert odds["pick10"]["expected_return_per_yuan"] == pytest.approx(
        0.5698397, abs=1e-7
    )


def test_frozen_file_is_pinned_and_reproducible_from_its_seed():
    frozen = ft.load_frozen()
    assert frozen["start_issue"] == 2026259
    assert frozen["start_date"] == "2026-09-26"
    assert frozen["frozen_at"] < "2026-09-26T21:30:00+08:00"
    numbers = [ticket["numbers"] for ticket in frozen["tickets"]]
    assert numbers == ft.generate_tickets(frozen["seed"])
    for ticket in frozen["tickets"]:
        halves = ft.pick10_halves(ticket["numbers"])
        assert [ticket["pick10"]["A"], ticket["pick10"]["B"]] == list(halves)
    assert frozen["exact_odds"] == json.loads(json.dumps(ft.exact_odds(numbers)))


def test_tampered_or_unpinned_frozen_file_is_rejected(tmp_path):
    frozen = json.loads(ft.FROZEN_PATH.read_text())
    edited = json.loads(json.dumps(frozen))
    edited["tickets"][0]["numbers"][1], edited["tickets"][1]["numbers"][1] = (
        edited["tickets"][1]["numbers"][1],
        edited["tickets"][0]["numbers"][1],
    )
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="changed after freezing"):
        ft.load_frozen(path)
    # A self-consistent rewrite still fails against the hash pinned in code.
    payload = {k: v for k, v in edited.items() if k != "payload_sha256"}
    path.write_text(json.dumps({**payload, "payload_sha256": ft._hash(payload)}))
    with pytest.raises(ValueError, match="changed after freezing"):
        ft.load_frozen(path)


def test_freeze_refuses_to_overwrite(tmp_path):
    path = tmp_path / "frozen.json"
    path.write_text("{}")
    with pytest.raises(FileExistsError):
        ft.freeze(path, "2026-09-26T18:00:00+08:00")
