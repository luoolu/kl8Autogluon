from __future__ import annotations

from collections.abc import Iterable, Sequence


def _filter_numbers(values: Iterable[int]) -> list[int]:
    return [v for v in values if 1 <= v <= 80]


def build_we_baseline_pool(q02_list: Sequence[int], q08_list: Sequence[int], size: int = 10) -> list[int]:
    """
    Build WE 10-number baseline pool:
    1) intersection of Q0.2 and Q0.8 (preserve Q0.2 order),
    2) fill with Q0.2 order,
    3) then Q0.8 order.
    """
    if size <= 0:
        return []

    q02_clean = _filter_numbers(q02_list)
    q08_clean = _filter_numbers(q08_list)
    q08_set = set(q08_clean)

    baseline: list[int] = []
    seen: set[int] = set()

    for num in q02_clean:
        if num in q08_set and num not in seen:
            baseline.append(num)
            seen.add(num)

    for num in q02_clean:
        if len(baseline) >= size:
            break
        if num not in seen:
            baseline.append(num)
            seen.add(num)

    for num in q08_clean:
        if len(baseline) >= size:
            break
        if num not in seen:
            baseline.append(num)
            seen.add(num)

    return baseline[:size]


def full_hit_flag(
    predicted: set[int],
    actual: set[int],
    expected_size: int,
    require_equal: bool,
) -> bool:
    """Return True if predicted hits full target under the given rule."""
    if len(predicted) != expected_size:
        return False
    if require_equal:
        return len(actual) == expected_size and predicted == actual
    return predicted.issubset(actual)


def full_hit_rate(
    predicted_sets: Sequence[set[int]],
    actual_sets: Sequence[set[int]],
    expected_size: int,
    require_equal: bool,
) -> float:
    if len(predicted_sets) != len(actual_sets):
        raise ValueError("predicted_sets and actual_sets length mismatch")
    if not predicted_sets:
        raise ValueError("predicted_sets is empty")
    flags = [
        full_hit_flag(predicted, actual, expected_size=expected_size, require_equal=require_equal)
        for predicted, actual in zip(predicted_sets, actual_sets)
    ]
    return sum(flags) / len(flags)
