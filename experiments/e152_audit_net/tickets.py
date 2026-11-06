"""E152 eight disjoint pick-10 tickets for draws 2026296-2026325.

Every partition of 1..80 into eight 10-sets has the same jackpot probability
(exact.partition_is_optimal), so nothing below can raise it. What the builder
does decide:

1. Which partition: each ticket is owned by one model "camp" and gets the
   numbers that camp ranks highest (a 0/1 integer program maximising the summed
   percentile preference). This keeps the forward test of E144/E151 going: if
   model-built tickets ever concentrated the draw, the per-draw maximum ticket
   hits would beat its exact null law.
2. Prize sharing, the one real lever (E139/E143): no two consecutive numbers in
   a ticket (the only crowding feature that held up out of sample), and at most
   3 numbers per bet-slip row (decade) and per slip column (last digit), so no
   ticket is a row, column or run pattern.

Inputs are today's production snapshot (cutoff 2026295, predicting 2026296) and
the draw history up to 2026295. The solve is deterministic, so the same inputs
always give the same tickets; the input and output hashes are frozen with them.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import exact as E  # noqa: E402

SNAPSHOT = ROOT / "Forecasted" / "kl8" / "2026-11-06" / "ALL_METHODS_PREDICTIONS.json"
DATA = ROOT / "Data" / "kl8_data.csv"
CUTOFF_ISSUE = 2026295
FIRST_TARGET = 2026296
OUT_JSON = HERE / "tickets_frozen.json"
OUT_CSV = HERE / "tickets.csv"

# AG_AutoETS_* / AG_DynamicOptimizedTheta_* in this snapshot are SeasonalNaive
# copies (statsforecast import failure, fixed in E152), so they are not models.
FALLBACK_COPIES = ("AG_AutoETS_", "AG_DynamicOptimizedTheta_")

CAMPS: dict[str, tuple[str, ...]] = {
    "LSTM": ("LSTM",),
    "LSTM_Cov": ("LSTM_Cov",),
    "xLSTM": ("xLSTM",),
    "xLSTM_Cov": ("xLSTM_Cov",),
    "AutoGluon": ("AutoGluon",),
    "NF+Sparse+FoundationTS": ("NeuralForecast", "Sparse", "FoundationTS"),
    "DensityOptimizer": ("DensityOptimizer",),
    "Frequency_30_90_365": (),
}
FREQ_WINDOWS = (30, 90, 365)
MAX_PER_DECADE = 3
MAX_PER_TAIL = 3
NUMBERS = np.arange(1, E.UNIVERSE + 1)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_history() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype={"issue": int})
    df = df[df["issue"] <= CUTOFF_ISSUE].sort_values("issue")
    assert int(df["issue"].iloc[-1]) == CUTOFF_ISSUE, "history must end at the cutoff"
    return df


def draw_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in df.columns if c not in ("issue", "date")][:20]
    m = np.zeros((len(df), E.UNIVERSE), dtype=np.int8)
    vals = df[cols].to_numpy(int)
    for r, row in enumerate(vals):
        assert len(set(row)) == 20 and row.min() >= 1 and row.max() <= 80
        m[r, row - 1] = 1
    return m


def camp_scores(snapshot: dict, hist: np.ndarray) -> tuple[np.ndarray, dict]:
    """(8, 80) percentile preference per camp, plus provenance."""
    preds = snapshot["predictions"]
    rows, meta = [], {}
    for camp, cats in CAMPS.items():
        if not cats:
            pct = np.mean(
                [rankdata(hist[-w:].mean(axis=0)) / E.UNIVERSE for w in FREQ_WINDOWS],
                axis=0,
            )
            rows.append(pct)
            meta[camp] = {"windows": list(FREQ_WINDOWS), "cutoff_issue": CUTOFF_ISSUE}
            continue
        pools = {
            tuple(sorted(p["numbers"]))
            for p in preds
            if p["category"] in cats
            and p["numbers"]
            and not p["method"].startswith(FALLBACK_COPIES)
        }
        counts = np.zeros(E.UNIVERSE)
        for pool in pools:
            counts[np.asarray(pool) - 1] += 1
        rows.append(rankdata(counts) / E.UNIVERSE)
        meta[camp] = {"categories": list(cats), "unique_pools": len(pools)}
    return np.vstack(rows), meta


def solve_partition(pref: np.ndarray) -> np.ndarray:
    """0/1 program: assign each number to one camp, 10 each, maximise preference."""
    n_c, n = pref.shape
    nv = n_c * n

    def var(c: int, i: int) -> int:
        return c * n + i

    a, lo, hi = [], [], []

    def add(coefs: dict[int, float], lb: float, ub: float) -> None:
        row = np.zeros(nv)
        for k, v in coefs.items():
            row[k] = v
        a.append(row)
        lo.append(lb)
        hi.append(ub)

    for i in range(n):  # each number in exactly one ticket
        add({var(c, i): 1 for c in range(n_c)}, 1, 1)
    for c in range(n_c):  # ten numbers per ticket
        add({var(c, i): 1 for i in range(n)}, E.TICKET_SIZE, E.TICKET_SIZE)
        for i in range(n - 1):  # no consecutive pair inside a ticket
            add({var(c, i): 1, var(c, i + 1): 1}, 0, 1)
        for d in range(8):  # slip row = decade 1-10, 11-20, ...
            add({var(c, i): 1 for i in range(d * 10, d * 10 + 10)}, 0, MAX_PER_DECADE)
        for t in range(10):  # slip column = last digit
            add({var(c, i): 1 for i in range(n) if (i + 1) % 10 == t}, 0, MAX_PER_TAIL)
    res = milp(
        c=-pref.ravel(),
        constraints=LinearConstraint(np.array(a), lo, hi),
        integrality=np.ones(nv),
        bounds=Bounds(0, 1),
    )
    assert res.success, res.message
    x = np.round(res.x).reshape(n_c, n).astype(int)
    assert (x.sum(axis=0) == 1).all() and (x.sum(axis=1) == E.TICKET_SIZE).all()
    return x


def max_run(nums: list[int]) -> int:
    best = run = 1
    for a, b in zip(nums, nums[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def build() -> dict:
    snapshot = json.loads(SNAPSHOT.read_text())
    assert snapshot["date"] == "2026-11-06"
    hist = draw_matrix(load_history())
    pref, meta = camp_scores(snapshot, hist)
    x = solve_partition(pref)
    unconstrained = pref.max(axis=0).sum()  # loose bound, for scale only
    tickets = []
    for c, camp in enumerate(CAMPS):
        nums = [int(v) for v in NUMBERS[x[c] == 1]]
        order = sorted(nums, key=lambda v: (-pref[c, v - 1], v))
        nested = {k: sorted(order[:k]) for k in (10, 9, 8, 7)}
        tickets.append(
            {
                "group": c + 1,
                "camp": camp,
                "pick10": nested[10],
                "pick9": nested[9],
                "pick8": nested[8],
                "pick7": nested[7],
                "mean_camp_percentile": round(
                    float(pref[c, np.asarray(nums) - 1].mean()), 4
                ),
                "max_run": max_run(nested[10]),
                "n_le_31": sum(v <= 31 for v in nums),
                "decades": [sum((v - 1) // 10 == d for v in nums) for d in range(8)],
            }
        )
    all_nums = sorted(v for t in tickets for v in t["pick10"])
    assert all_nums == list(range(1, 81)), "tickets must partition 1..80"

    odds = {}
    for k in (10, 9, 8, 7):
        p1 = E.p_all_k_drawn(k)
        pu = E.p_union_disjoint(k)
        odds[str(k)] = {
            "one_ticket_per_draw_one_in": round(float(1 / p1)),
            "any_of_8_per_draw_one_in": round(float(1 / pu)),
            "any_of_8_in_30_draws": E.p_at_least_once(pu),
            "any_of_8_in_30_draws_one_in": round(1 / E.p_at_least_once(pu)),
        }
    payload = {
        "experiment": "E152",
        "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(
            timespec="seconds"
        ),
        "cutoff_issue": CUTOFF_ISSUE,
        "target_issues": [FIRST_TARGET, FIRST_TARGET + E.HORIZON - 1],
        "scope": (
            "not a prediction: any partition of 1..80 into eight 10-sets has the same "
            "jackpot probability; the camp preferences only choose which partition"
        ),
        "constraints": {
            "partition_of_1_80": True,
            "no_consecutive_pair_in_ticket": True,
            "max_per_slip_row_decade": MAX_PER_DECADE,
            "max_per_slip_column_last_digit": MAX_PER_TAIL,
        },
        "camps": meta,
        "excluded_fallback_copies": list(FALLBACK_COPIES),
        "objective_vs_unconstrained_bound": [
            round(float((pref * x).sum()), 4),
            round(float(unconstrained), 4),
        ],
        "tickets": tickets,
        "exact_odds": odds,
        "inputs_sha256": {
            str(SNAPSHOT.relative_to(ROOT)): sha256_file(SNAPSHOT),
            "kl8_draws_through_cutoff": hashlib.sha256(hist.tobytes()).hexdigest(),
        },
    }
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    payload["sha256"] = hashlib.sha256(body).hexdigest()
    return payload


def main() -> int:
    if OUT_JSON.exists():
        print(f"{OUT_JSON.name} already frozen; refusing to regenerate")
        return 1
    payload = build()
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    pd.DataFrame(
        [
            {
                "group": t["group"],
                "camp": t["camp"],
                **{
                    f"pick{k}": " ".join(f"{v:02d}" for v in t[f"pick{k}"])
                    for k in (10, 9, 8, 7)
                },
            }
            for t in payload["tickets"]
        ]
    ).to_csv(OUT_CSV, index=False)
    for t in payload["tickets"]:
        print(t["group"], f"{t['camp']:<24}", " ".join(f"{v:02d}" for v in t["pick10"]))
    print("sha256", payload["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
