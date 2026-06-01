"""E101 — PRIZE META analysis.

The extra_* columns in Data/kl8_data.csv carry the prize/sales metadata:
  extra_1 = total sales amount (comma-formatted string)  -> SALES proxy
  extra_2 = prize pool / jackpot amount (string)          -> JACKPOT/POOL proxy
  extra_3,5,7,...,? = winner counts per prize tier
  extra_4,6,8,...   = prize-per-winner per tier
Top-tier winner count (selecting 10-of-10 etc.) is the rarest demand signal.

Hypothesis to falsify: does ANY sales/jackpot/winner-count feature measured at
draw t (using ONLY value at <= t, lagged) correlate with ANY feature of the
NEXT draw's number distribution (t+1)? If lottery draws are fair, NO causal
link can exist between how much money/people bet and which balls fall next.

Next-draw distribution features tested (all computed on draw t+1's 20 numbers):
  - sum of numbers
  - mean / spread (std)
  - count in low half (1-40)
  - count odd
  - max consecutive overlap with previous draw
  - per-number occupancy (80 binary targets) — scanned with BH-FDR

Sales/jackpot/winner features at t (lagged predictors, value known at draw t):
  - sales (extra_1)
  - pool (extra_2)
  - sales change vs t-1
  - top-tier winner count (highest-prize tier count)
  - total winners (sum of all count columns)

All correlations get Pearson r + permutation p (shuffle the predictor in time),
and the 80-number scan gets BH-FDR.  Default verdict = noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import DATA_PATH, N_NUMS, NUM_COLS, bh_fdr  # noqa: E402

ART = Path(__file__).resolve().parent / "m_prize_meta.json"
RNG_SEED = 20260530
N_PERM = 2000


def _num(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    ).to_numpy(dtype=float)


def load_prize_features() -> tuple[pd.DataFrame, np.ndarray]:
    """Return prize-feature DataFrame aligned to the same issue order/dedup as
    load_draws(), plus the occupancy matrix."""
    df = pd.read_csv(DATA_PATH)
    df = (
        df.sort_values("issue")
        .drop_duplicates("issue", keep="last")
        .reset_index(drop=True)
    )

    sales = _num(df["extra_1"])
    pool = _num(df["extra_2"])

    # winner-count columns: extra_3,5,7,... (odd extras after the two amounts)
    # prize-per-winner columns: extra_4,6,8,...
    count_cols = [f"extra_{i}" for i in range(3, 81, 2)]
    counts = np.column_stack([_num(df[c]) for c in count_cols])
    total_winners = np.nansum(counts, axis=1)
    # "top-tier" = the rarest/highest prize: extra_17 had median 2 (10-of-10
    # jackpot-class). Use the column with the smallest median nonzero count as
    # the top tier proxy, plus explicit extra_17.
    top_tier = _num(df["extra_17"])

    feats = pd.DataFrame(
        {
            "issue": df["issue"].to_numpy(),
            "sales": sales,
            "pool": pool,
            "total_winners": total_winners,
            "top_tier_winners": top_tier,
        }
    )
    feats["sales_change"] = np.concatenate([[np.nan], np.diff(sales)])

    occ = np.zeros((len(df), N_NUMS), dtype=bool)
    nums = df[NUM_COLS].to_numpy(dtype=int)
    rows = np.repeat(np.arange(len(df)), 20)
    occ[rows, nums.reshape(-1) - 1] = True
    return feats, occ


def next_draw_features(occ: np.ndarray) -> dict[str, np.ndarray]:
    """Distribution features of EACH draw (we'll align predictor[t] vs target[t+1])."""
    T = occ.shape[0]
    nums_per = [np.where(occ[t])[0] + 1 for t in range(T)]
    summ = np.array([n.sum() for n in nums_per], dtype=float)
    meanv = np.array([n.mean() for n in nums_per], dtype=float)
    stdv = np.array([n.std() for n in nums_per], dtype=float)
    low = np.array([(n <= 40).sum() for n in nums_per], dtype=float)
    odd = np.array([(n % 2 == 1).sum() for n in nums_per], dtype=float)
    overlap_prev = np.full(T, np.nan)
    for t in range(1, T):
        overlap_prev[t] = int((occ[t] & occ[t - 1]).sum())
    return {
        "sum": summ,
        "mean": meanv,
        "std": stdv,
        "low_half_count": low,
        "odd_count": odd,
        "overlap_with_prev": overlap_prev,
    }


def perm_corr_p(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, float]:
    """Pearson r and permutation p (shuffle x), two-sided, on the common
    finite-mask."""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 30 or np.std(x) == 0 or np.std(y) == 0:
        return (float("nan"), 1.0)
    r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        null[i] = np.corrcoef(rng.permutation(x), y)[0, 1]
    p = (np.sum(np.abs(null) >= abs(r)) + 1) / (N_PERM + 1)
    return (round(r, 4), float(p))


def main() -> None:
    feats, occ = load_prize_features()
    T = occ.shape[0]
    print(f"loaded T={T} draws with prize features")
    print("feature ranges:")
    for c in ["sales", "pool", "total_winners", "top_tier_winners"]:
        v = feats[c].to_numpy()
        print(
            f"  {c:18s} n={np.isfinite(v).sum()} "
            f"min={np.nanmin(v):.1f} med={np.nanmedian(v):.1f} max={np.nanmax(v):.1f}"
        )

    ndf = next_draw_features(occ)

    predictors = ["sales", "pool", "total_winners", "top_tier_winners", "sales_change"]
    targets = list(ndf.keys())

    # === scalar-feature grid: predictor[t] vs target[t+1] (causal lag) ===
    grid = {}
    pvals = []
    pkeys = []
    seed = RNG_SEED
    for pf in predictors:
        pv = feats[pf].to_numpy()
        x = pv[:-1]  # value at draw t
        for tf in targets:
            tv = ndf[tf][1:]  # feature of draw t+1
            r, p = perm_corr_p(x, tv, seed)
            seed += 1
            grid[f"{pf}__vs__next_{tf}"] = {"r": r, "perm_p": p}
            if np.isfinite(r):
                pvals.append(p)
                pkeys.append(f"{pf}__vs__next_{tf}")
    pvals = np.array(pvals)
    rej = bh_fdr(pvals, q=0.05)
    n_grid_sig = int(rej.sum())
    sig_grid = [pkeys[i] for i in np.where(rej)[0]]

    # === 80-number scan: does sales[t] predict next-draw occupancy of number n? ===
    # point-biserial corr between sales[t] (continuous) and occ[t+1, n] (binary)
    sales = feats["sales"].to_numpy()[:-1]
    pool = feats["pool"].to_numpy()[:-1]
    occ_next = occ[1:]  # (T-1, 80)
    m = np.isfinite(sales)
    sales_m = sales[m]
    pool_m = pool[m]
    occ_next_m = occ_next[m]

    def scan(pred: np.ndarray) -> dict:
        ps, rs = [], []
        for n in range(N_NUMS):
            y = occ_next_m[:, n].astype(float)
            if y.std() == 0:
                ps.append(1.0)
                rs.append(0.0)
                continue
            r, p = stats.pearsonr(pred, y)
            ps.append(p)
            rs.append(r)
        ps = np.array(ps)
        rs = np.array(rs)
        rej = bh_fdr(ps, q=0.05)
        return {
            "n_fdr_significant": int(rej.sum()),
            "min_p": float(ps.min()),
            "max_abs_r": round(float(np.abs(rs).max()), 4),
            "argmax_number": int(np.argmax(np.abs(rs)) + 1),
        }

    sales_scan = scan(sales_m)
    pool_scan = scan(pool_m)

    # === jackpot rollover effect: does pool spike (no top-tier winner) at t
    # change next-draw distribution? compare next-draw overlap_with_prev mean ===
    top = feats["top_tier_winners"].to_numpy()[:-1]
    no_jackpot = np.isfinite(top) & (top == 0)
    yes_jackpot = np.isfinite(top) & (top > 0)
    nxt_sum = ndf["sum"][1:]
    valid = np.isfinite(nxt_sum)
    a = nxt_sum[no_jackpot & valid]
    b = nxt_sum[yes_jackpot & valid]
    if a.size > 10 and b.size > 10:
        tt = stats.ttest_ind(a, b, equal_var=False)
        jackpot_effect = {
            "n_no_jackpot": int(a.size),
            "n_yes_jackpot": int(b.size),
            "next_sum_mean_no": round(float(a.mean()), 2),
            "next_sum_mean_yes": round(float(b.mean()), 2),
            "t": round(float(tt.statistic), 3),
            "p": float(tt.pvalue),
        }
    else:
        jackpot_effect = {"note": "insufficient split sizes", "n_yes": int(b.size)}

    out = {
        "T": T,
        "seed": RNG_SEED,
        "n_perm": N_PERM,
        "scalar_grid": grid,
        "scalar_grid_n_comparisons": len(pvals),
        "scalar_grid_n_fdr_significant": n_grid_sig,
        "scalar_grid_significant_keys": sig_grid,
        "scalar_grid_min_p": float(pvals.min()),
        "sales_vs_80numbers_scan": sales_scan,
        "pool_vs_80numbers_scan": pool_scan,
        "jackpot_rollover_effect_on_next_sum": jackpot_effect,
        "total_number_scan_comparisons": 2 * N_NUMS,
    }

    # verdict
    grid_real = n_grid_sig > 0
    scan_real = (
        sales_scan["n_fdr_significant"] > 0 or pool_scan["n_fdr_significant"] > 0
    )
    jp = jackpot_effect.get("p", 1.0)
    jackpot_real = isinstance(jp, float) and jp < 0.05
    out["verdict"] = {
        "scalar_grid_signal": bool(grid_real),
        "number_scan_signal": bool(scan_real),
        "jackpot_rollover_signal": bool(jackpot_real),
        "any_prize_meta_signal": bool(grid_real or scan_real or jackpot_real),
    }

    ART.write_text(json.dumps(out, indent=2))
    print("\n=== PRIZE META RESULT ===")
    print(
        f"scalar grid: {len(pvals)} comparisons, {n_grid_sig} FDR-sig, "
        f"min_p={pvals.min():.4f}"
    )
    print(
        f"sales->80nums: {sales_scan['n_fdr_significant']} FDR-sig, "
        f"min_p={sales_scan['min_p']:.4f}, max|r|={sales_scan['max_abs_r']}"
    )
    print(
        f"pool->80nums:  {pool_scan['n_fdr_significant']} FDR-sig, "
        f"min_p={pool_scan['min_p']:.4f}, max|r|={pool_scan['max_abs_r']}"
    )
    print(f"jackpot rollover effect: {jackpot_effect}")
    print(json.dumps(out["verdict"], indent=2))
    print(f"\nartifact: {ART}")


if __name__ == "__main__":
    main()
