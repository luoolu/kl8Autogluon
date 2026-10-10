"""E151 archive panel: strict same-day pre-draw gate + draw-replacement null.

Reuses the E146 loader (`Tools.high_hit_research.load_snapshot`): a snapshot
day enters the panel only when the report date equals the folder date, the
report was generated before that day's 21:30 draw, its data cut-off is the
previous draw, every AutoGluon row carries a same-day pre-draw timestamp and a
real draw exists on that date. Every draw in the requested range is accounted
for: days without a snapshot are listed in `excluded` too, so the panel's
coverage is explicit. Metadata checks are not immutable custody; backfill
cannot be excluded for any single pool.

The null keeps every archived pool and replaces only the draw (E148), so pool
overlap, method correlation and pool counts are all preserved.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Tools.high_hit_research import load_draws, load_snapshot  # noqa: E402

GATE_EXCEPTIONS = (OSError, ValueError, KeyError, TypeError)
DATA_PATH = ROOT / "Data" / "kl8_data.csv"
SNAPSHOT_ROOT = ROOT / "Forecasted" / "kl8"
SNAPSHOT_FILE = "ALL_METHODS_PREDICTIONS.json"


@dataclass(frozen=True)
class Panel:
    days: list
    excluded: dict
    draws_in_range: int = 0

    @property
    def issues(self) -> list[int]:
        return [int(d["issue"]) for d in self.days]


@dataclass(frozen=True)
class Simulation:
    methods: list
    observed: np.ndarray  # (days, methods) int8, -1 when the method had no pool
    null: np.ndarray  # (n_null, days, methods) int8
    pool_obs: list  # per day: hits of each distinct pool
    pool_null: list  # per day: (n_null, pools) hits under random draws


def load_all_draws(path: Path = DATA_PATH) -> list[dict]:
    return load_draws(path)


def load_panel(root, draws, start: str, end: str) -> Panel:
    root = Path(root)
    by_date = {d["date"]: d for d in draws}
    position = {d["issue"]: i for i, d in enumerate(draws)}
    in_range = [d for d in draws if start <= d["date"] <= end]
    days, excluded = [], {}
    for draw in in_range:
        day = draw["date"]
        folder = root / day
        if not folder.is_dir():
            excluded[day] = "no snapshot folder"
            continue
        if not (folder / SNAPSHOT_FILE).exists():
            excluded[day] = f"no {SNAPSHOT_FILE}"
            continue
        try:
            snapshot = load_snapshot(folder, draws)
        except GATE_EXCEPTIONS as exc:
            excluded[day] = str(exc)
            continue
        days.append(
            {
                "date": day,
                "issue": int(draw["issue"]),
                "pos": int(position[draw["issue"]]),
                "numbers": list(draw["numbers"]),
                "pools": snapshot["pools"],
                "audit": snapshot["audit"],
            }
        )
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            day = folder.name
            if (
                start <= day <= end
                and day not in by_date
                and (folder / SNAPSHOT_FILE).exists()
            ):
                excluded[day] = "no draw on this date"
    return Panel(days=days, excluded=excluded, draws_in_range=len(in_range))


def random_draw_matrix(rng: np.random.Generator, n: int) -> np.ndarray:
    keys = rng.random((n, 80))
    picks = np.argpartition(keys, 20, axis=1)[:, :20]
    out = np.zeros((n, 80), dtype=np.int8)
    np.put_along_axis(out, picks, 1, axis=1)
    return out


def pool_matrix(pools) -> np.ndarray:
    m = np.zeros((len(pools), 80), dtype=np.int8)
    for i, pool in enumerate(pools):
        m[i, np.asarray(pool["numbers"], dtype=int) - 1] = 1
    return m


def simulate(days, rng: np.random.Generator, n_null: int) -> Simulation:
    """Observed hits and `n_null` draw-replacement replicates on a common method axis."""
    methods = sorted({a for day in days for p in day["pools"] for a in p["aliases"]})
    index = {m: i for i, m in enumerate(methods)}
    observed = np.full((len(days), len(methods)), -1, dtype=np.int8)
    null = np.full((n_null, len(days), len(methods)), -1, dtype=np.int8)
    pool_obs, pool_null = [], []
    for d, day in enumerate(days):
        m = pool_matrix(day["pools"])
        actual = np.zeros(80, dtype=np.int8)
        actual[np.asarray(day["numbers"], dtype=int) - 1] = 1
        obs = (m.astype(np.int16) @ actual).astype(np.int8)
        sim = (random_draw_matrix(rng, n_null).astype(np.int16) @ m.T).astype(np.int8)
        pool_obs.append(obs)
        pool_null.append(sim)
        for p, pool in enumerate(day["pools"]):
            cols = [index[a] for a in pool["aliases"]]
            observed[d, cols] = obs[p]
            null[:, d, cols] = sim[:, p : p + 1]
    return Simulation(methods, observed, null, pool_obs, pool_null)


def hits_and_null(days, rng: np.random.Generator, n_null: int):
    sim = simulate(days, rng, n_null)
    return sim.methods, sim.observed, sim.null
