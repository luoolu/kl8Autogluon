"""E155 — how much could *choosing numbers* raise the pick-10 jackpot probability?

Under uniform draws every 10-number ticket hits 10/10 with probability
C(70,10)/C(80,20) = 1/8,911,711, so selection can only matter if the draw is
not uniform. This module measures the largest non-uniformity the draw history
cannot rule out and converts it into a ceiling on the jackpot probability that
any selection rule could reach.

Two families of departures are covered:

* per-number propensities (number i is drawn with probability 0.25*(1+eps_i));
* pair interactions (numbers i, j appear together with probability
  q2*(1+eta_ij), q2 = 20*19/(80*79)).

For each family: (1) dispersion test against the exact null (Monte Carlo over
uniform 20-of-80 draws), (2) split-half persistence, (3) method-of-moments
estimate and one-sided 95% upper bound of the heterogeneity s.d., (4) the gain
of the best selection rule at that upper bound.

Part (4) for propensities is exact: draws follow the conditional-Bernoulli
model P(D) ∝ prod_{i in D} w_i, where the probability that a ticket T is fully
drawn is  prod_{i in T} w_i * e_10(w without T) / e_20(w)  (e_k = elementary
symmetric polynomial). Part (4) for pairs is first order in eta.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
UNIVERSE = 80
DRAWN = 20
TICKET = 10
N_TICKETS = 8
P_NUM = DRAWN / UNIVERSE  # 0.25
Q_PAIR = DRAWN * (DRAWN - 1) / (UNIVERSE * (UNIVERSE - 1))
P_JACKPOT = math.comb(UNIVERSE - TICKET, DRAWN - TICKET) / math.comb(UNIVERSE, DRAWN)
IU = np.triu_indices(UNIVERSE, 1)
LAST_ISSUE = 2026299  # the recorded results use the 2120 draws up to this issue


# ───────────────────────────── data ─────────────────────────────


def draw_matrix(path: Path | None = None, last_issue: int | None = None) -> np.ndarray:
    """(N, 80) 0/1 occupancy of every draw up to ``last_issue``, ordered by issue."""
    df = pd.read_csv(path or ROOT / "Data" / "kl8_data.csv")
    df = df.sort_values("issue").drop_duplicates("issue", keep="last")
    if last_issue is not None:
        df = df[df["issue"] <= last_issue]
    nums = df[[f"num_{i}" for i in range(1, DRAWN + 1)]].to_numpy()
    x = np.zeros((len(nums), UNIVERSE), dtype=np.int8)
    x[np.arange(len(nums))[:, None], nums - 1] = 1
    return x


def uniform_history(n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """One simulated history of uniform 20-of-80 draws, shape (n_draws, 80)."""
    order = rng.random((n_draws, UNIVERSE)).argsort(axis=1)[:, :DRAWN]
    x = np.zeros((n_draws, UNIVERSE), dtype=np.int8)
    x[np.arange(n_draws)[:, None], order] = 1
    return x


# ───────────────────────── dispersion statistics ─────────────────────────


def marginal_chi2(x: np.ndarray) -> float:
    """Pearson statistic of the 80 frequencies, scaled so the null is ~chi2(79)."""
    n = x.shape[0]
    counts = x.sum(axis=0).astype(float)
    d = ((counts - n * P_NUM) ** 2).sum()
    return float(d / (UNIVERSE * n * P_NUM * (1 - P_NUM)) * (UNIVERSE - 1))


def pair_deviation_matrix(x: np.ndarray) -> np.ndarray:
    """Symmetric 80x80 matrix of relative pair-count deviations (0 diagonal)."""
    n = x.shape[0]
    xi = x.astype(np.int32)
    d = (xi.T @ xi) / (n * Q_PAIR) - 1.0
    np.fill_diagonal(d, 0.0)
    return d


def interaction_matrix(x: np.ndarray) -> np.ndarray:
    """Pair deviations with every number's main effect removed.

    A number that is drawn more often lifts all 79 of its pair counts, so raw
    pair deviations mostly restate the frequencies. Least-squares fit of
    d_ij = a_i + a_j (i != j) and return the residual r_ij (0 diagonal): what
    is left is co-occurrence beyond what the two frequencies explain.
    """
    d = pair_deviation_matrix(x)
    m = d.shape[0]
    row = d.sum(axis=1)
    total = row.sum() / (2 * (m - 1))
    a = (row - total) / (m - 2)
    r = d - a[:, None] - a[None, :]
    np.fill_diagonal(r, 0.0)
    return r


def pair_index(x: np.ndarray) -> float:
    """Mean squared pair interaction over its binomial variance (null ≈ 1)."""
    n = x.shape[0]
    r = interaction_matrix(x)[IU]
    return float((r**2).mean() / ((1 - Q_PAIR) / (n * Q_PAIR)))


def split_half_r(x: np.ndarray) -> tuple[float, float]:
    """Correlation of first-half vs second-half deviations: numbers, pairs."""
    h = x.shape[0] // 2
    a, b = x[:h], x[h:]
    r_num = float(np.corrcoef(a.mean(0), b.mean(0))[0, 1])
    r_pair = float(
        np.corrcoef(interaction_matrix(a)[IU], interaction_matrix(b)[IU])[0, 1]
    )
    return r_num, r_pair


@dataclass(frozen=True)
class NullCalibration:
    chi2: np.ndarray
    pair_idx: np.ndarray
    r_num: np.ndarray
    r_pair: np.ndarray


def calibrate_null(n_draws: int, reps: int, seed: int) -> NullCalibration:
    rng = np.random.default_rng(seed)
    chi2, pidx, rn, rp = [], [], [], []
    for _ in range(reps):
        h = uniform_history(n_draws, rng)
        chi2.append(marginal_chi2(h))
        pidx.append(pair_index(h))
        a, b = split_half_r(h)
        rn.append(a)
        rp.append(b)
    return NullCalibration(*(np.asarray(v) for v in (chi2, pidx, rn, rp)))


def upper_bound_sd(obs: float, null_q05: float, inflation_per_var: float) -> float:
    """One-sided 95% upper bound of a heterogeneity s.d.

    The statistic scales as null * (1 + c * sd^2); the bound is the largest sd
    for which the observed value is still above the 5% quantile.
    """
    ratio = obs / null_q05 - 1.0
    return math.sqrt(max(ratio, 0.0) / inflation_per_var)


# ───────────────── conditional-Bernoulli model (propensities) ─────────────────


def esp(weights: np.ndarray, k_max: int) -> np.ndarray:
    """Elementary symmetric polynomials e_0..e_kmax of ``weights``."""
    e = np.zeros(k_max + 1)
    e[0] = 1.0
    for w in weights:
        e[1:] = e[1:] + w * e[:-1]
    return e


def ticket_probability(weights: np.ndarray, ticket: np.ndarray) -> float:
    """P(all numbers of ``ticket`` are drawn) under P(D) ∝ prod_{i in D} w_i."""
    mask = np.ones(len(weights), dtype=bool)
    mask[ticket] = False
    rest = esp(weights[mask], DRAWN - len(ticket))[DRAWN - len(ticket)]
    return float(np.prod(weights[ticket]) * rest / esp(weights, DRAWN)[DRAWN])


def inclusion_probabilities(weights: np.ndarray) -> np.ndarray:
    total = esp(weights, DRAWN)[DRAWN]
    out = np.empty(len(weights))
    for i in range(len(weights)):
        rest = np.delete(weights, i)
        out[i] = weights[i] * esp(rest, DRAWN - 1)[DRAWN - 1] / total
    return out


def weights_with_sd(sd_eps: float, rng: np.random.Generator) -> np.ndarray:
    """Random propensity weights whose inclusion probabilities have relative
    s.d. ``sd_eps`` around 0.25 (exactly, after two rescalings)."""
    if sd_eps <= 0:
        return np.ones(UNIVERSE)
    z = rng.standard_normal(UNIVERSE)
    z = (z - z.mean()) / z.std()
    scale = sd_eps / (1 - P_NUM)
    for _ in range(3):
        w = np.exp(scale * z)
        eps = inclusion_probabilities(w) / P_NUM - 1.0
        scale *= sd_eps / eps.std()
    return np.exp(scale * z)


def sample_history(
    weights: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact conditional-Bernoulli sampling by rejection on the total."""
    lo, hi = 1e-6, 1e6
    for _ in range(200):  # solve sum p_i = 20 for the tilt
        lam = math.sqrt(lo * hi)
        s = (lam * weights / (1 + lam * weights)).sum()
        lo, hi = (lam, hi) if s < DRAWN else (lo, lam)
    p = lam * weights / (1 + lam * weights)
    rows: list[np.ndarray] = []
    got = 0
    while got < n_draws:
        cand = rng.random((n_draws * 12, UNIVERSE)) < p
        keep = cand[cand.sum(axis=1) == DRAWN]
        rows.append(keep)
        got += len(keep)
    return np.concatenate(rows)[:n_draws].astype(np.int8)


def sorted_partition(order: np.ndarray) -> np.ndarray:
    """Chunk ``order`` (best first) into eight tickets of ten."""
    return order.reshape(N_TICKETS, TICKET)


def snake_partition(order: np.ndarray) -> np.ndarray:
    """Balanced partition: deal ranks 1..80 out in snake order."""
    tickets: list[list[int]] = [[] for _ in range(N_TICKETS)]
    for rank, num in enumerate(order):
        rnd, pos = divmod(rank, N_TICKETS)
        tickets[pos if rnd % 2 == 0 else N_TICKETS - 1 - pos].append(int(num))
    return np.asarray(tickets)


def net_multiplier(weights: np.ndarray, partition: np.ndarray) -> float:
    """sum_k P(ticket k) / (8 * uniform jackpot probability)."""
    total = sum(ticket_probability(weights, t) for t in partition)
    return total / (N_TICKETS * P_JACKPOT)


def propensity_ceiling(
    sd_eps: float, n_draws: int, reps: int, seed: int
) -> dict[str, float]:
    """Average jackpot multipliers of several selection rules when the true
    relative s.d. of inclusion probabilities is ``sd_eps``."""
    rng = np.random.default_rng(seed)
    acc: dict[str, list[float]] = {
        k: []
        for k in (
            "ticket_hot10",
            "ticket_cold10",
            "ticket_oracle",
            "net_sorted_by_history",
            "net_random",
            "net_balanced",
            "net_oracle_sorted",
            "chi2",
        )
    }
    for _ in range(reps):
        w = weights_with_sd(sd_eps, rng)
        hist = sample_history(w, n_draws, rng)
        counts = hist.sum(axis=0) + rng.random(UNIVERSE) * 1e-6  # random ties
        by_hist = np.argsort(-counts)
        by_truth = np.argsort(-w)
        acc["ticket_hot10"].append(ticket_probability(w, by_hist[:TICKET]) / P_JACKPOT)
        acc["ticket_cold10"].append(
            ticket_probability(w, by_hist[-TICKET:]) / P_JACKPOT
        )
        acc["ticket_oracle"].append(
            ticket_probability(w, by_truth[:TICKET]) / P_JACKPOT
        )
        acc["net_sorted_by_history"].append(
            net_multiplier(w, sorted_partition(by_hist))
        )
        acc["net_random"].append(
            net_multiplier(w, sorted_partition(rng.permutation(UNIVERSE)))
        )
        acc["net_balanced"].append(net_multiplier(w, snake_partition(by_hist)))
        acc["net_oracle_sorted"].append(net_multiplier(w, sorted_partition(by_truth)))
        acc["chi2"].append(marginal_chi2(hist))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["sd_eps"] = sd_eps
    out["reps"] = reps
    return out


# ───────────────────── pair interactions (first order) ─────────────────────


def best_ticket_by_pairs(
    dev: np.ndarray, rng: np.random.Generator, restarts: int = 20, sweeps: int = 60
) -> tuple[float, np.ndarray]:
    """Local search for the 10-set with the largest within-set deviation sum."""
    best_val, best_set = -np.inf, None
    for _ in range(restarts):
        inside = np.zeros(UNIVERSE, dtype=bool)
        inside[rng.choice(UNIVERSE, TICKET, replace=False)] = True
        link = dev[:, inside].sum(axis=1)  # each number's deviation sum to the set
        improved = True
        it = 0
        while improved and it < sweeps:
            improved = False
            it += 1
            for out_i in np.flatnonzero(inside):
                # gain of swapping out_i for candidate c
                gain = (link - dev[:, out_i]) - link[out_i]
                gain[inside] = -np.inf
                c = int(np.argmax(gain))
                if gain[c] > 1e-12:
                    inside[out_i], inside[c] = False, True
                    link = link - dev[:, out_i] + dev[:, c]
                    improved = True
        idx = np.flatnonzero(inside)
        val = float(dev[np.ix_(idx, idx)].sum() / 2)
        if val > best_val:
            best_val, best_set = val, idx
    return best_val, best_set


def best_partition_by_pairs(
    dev: np.ndarray, rng: np.random.Generator, restarts: int = 6, sweeps: int = 40
) -> tuple[float, np.ndarray]:
    """Local search for the partition with the largest total within-ticket
    deviation sum (pairwise swaps between tickets until no swap improves)."""
    best_val, best_lab = -np.inf, None
    for _ in range(restarts):
        lab = np.repeat(np.arange(N_TICKETS), TICKET)
        rng.shuffle(lab)
        onehot = np.eye(N_TICKETS)[lab]  # (80, 8)
        link = dev @ onehot  # link[i, k] = sum of dev between i and ticket k
        for _ in range(sweeps):
            improved = False
            for i in rng.permutation(UNIVERSE):
                a = lab[i]
                # swap i (ticket a) with j (ticket b): gain
                b = lab
                gain = (
                    link[i, b]
                    - link[i, a]
                    + link[np.arange(UNIVERSE), a]
                    - link[np.arange(UNIVERSE), b]
                    - 2 * dev[i]
                )
                gain[b == a] = -np.inf
                j = int(np.argmax(gain))
                if gain[j] > 1e-12:
                    bj = lab[j]
                    lab[i], lab[j] = bj, a
                    link[:, a] += dev[:, j] - dev[:, i]
                    link[:, bj] += dev[:, i] - dev[:, j]
                    improved = True
            if not improved:
                break
        val = float(
            sum(dev[np.ix_(lab == k, lab == k)].sum() / 2 for k in range(N_TICKETS))
        )
        if val > best_val:
            best_val, best_lab = val, lab.copy()
    return best_val, best_lab


def first_order_gain_per_sum(sd_eta: float, v_res: float) -> float:
    """Expected log-multiplier of a ticket per unit of its observed within-ticket
    interaction sum: shrink the observation to the pair effect, convert the
    pair effect to a coupling, convert the coupling sum to a log-multiplier."""
    shrink = sd_eta**2 / (sd_eta**2 + v_res)
    return TICKET_PER_WITHIN * shrink / ETA_PER_COUPLING


def centred_couplings(sd: float, rng: np.random.Generator) -> np.ndarray:
    """Random symmetric couplings J (0 diagonal) with every row summing to 0,
    so the model has pair interactions but no per-number main effect."""
    g = rng.standard_normal((UNIVERSE, UNIVERSE))
    j = np.triu(g, 1)
    j = j + j.T
    m = UNIVERSE
    row = j.sum(axis=1)
    total = row.sum() / (2 * (m - 1))
    a = (row - total) / (m - 2)
    j = j - a[:, None] - a[None, :]
    np.fill_diagonal(j, 0.0)
    return j * (sd / j[IU].std())


def energy(x: np.ndarray, j: np.ndarray) -> np.ndarray:
    """H(D) = sum_{i<j in D} J_ij for each row of the 0/1 matrix ``x``."""
    xf = x.astype(np.float64)
    return 0.5 * np.einsum("ti,ti->t", xf @ j, xf)


def draws_containing(
    ticket: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """``k`` uniform draws conditioned on containing ``ticket``."""
    rest = np.setdiff1d(np.arange(UNIVERSE), ticket)
    pick = rng.random((k, len(rest))).argsort(axis=1)[:, : DRAWN - len(ticket)]
    x = np.zeros((k, UNIVERSE), dtype=np.int8)
    x[:, ticket] = 1
    x[np.arange(k)[:, None], rest[pick]] = 1
    return x


def pair_model_simulation(
    sd_j: float,
    n_draws: int,
    reps: int,
    seed: int,
    null_index: float,
    k_eval: int = 30_000,
) -> dict[str, float]:
    """Selection rules under P(D) ∝ exp(sum_{i<j in D} J_ij), J centred.

    Histories are drawn by sampling-importance-resampling from uniform draws;
    a ticket's jackpot multiplier is E0[e^H | T ⊂ D] / E0[e^H], estimated with
    ``k_eval`` uniform draws per ticket. Returns averages over ``reps`` worlds.
    """
    rng = np.random.default_rng(seed)
    keys = (
        "index_ratio",
        "ticket_by_history",
        "ticket_oracle",
        "net_by_history",
        "net_oracle",
        "net_random",
        "first_order_ticket",
        "first_order_net",
    )
    acc: dict[str, list[float]] = {k: [] for k in keys}
    v_res = null_index * (1 - Q_PAIR) / (n_draws * Q_PAIR)
    for _ in range(reps):
        j = centred_couplings(sd_j, rng)
        base = uniform_history(60 * n_draws, rng)
        w = np.exp(energy(base, j))
        z0 = float(w.mean())
        hist = base[rng.choice(len(base), n_draws, replace=False, p=w / w.sum())]
        acc["index_ratio"].append(pair_index(hist) / null_index)

        def mult(ticket: np.ndarray) -> float:
            return float(
                np.exp(energy(draws_containing(ticket, k_eval, rng), j)).mean() / z0
            )

        def net(labels: np.ndarray) -> float:
            return float(
                np.mean([mult(np.flatnonzero(labels == k)) for k in range(N_TICKETS)])
            )

        dev = interaction_matrix(hist)
        s_obs, t_hist = best_ticket_by_pairs(dev, rng, restarts=8)
        w_obs, lab_hist = best_partition_by_pairs(dev, rng, restarts=2)
        _, t_true = best_ticket_by_pairs(j, rng, restarts=8)
        _, lab_true = best_partition_by_pairs(j, rng, restarts=2)
        lab_rand = rng.permutation(np.repeat(np.arange(N_TICKETS), TICKET))
        acc["ticket_by_history"].append(mult(t_hist))
        acc["ticket_oracle"].append(mult(t_true))
        acc["net_by_history"].append(net(lab_hist))
        acc["net_oracle"].append(net(lab_true))
        acc["net_random"].append(net(lab_rand))
        sd_eta = sd_j * ETA_PER_COUPLING
        gain = first_order_gain_per_sum(sd_eta, v_res)
        acc["first_order_ticket"].append(math.exp(gain * s_obs))
        acc["first_order_net"].append(1 + gain * w_obs / N_TICKETS)
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out.update(sd_j=sd_j, sd_eta=sd_j * ETA_PER_COUPLING, reps=reps)
    return out


# First-order algebra for couplings whose rows sum to zero (see E155_RESULTS.md).
# log-multiplier of a ticket = TICKET_PER_WITHIN * (sum of J inside the ticket):
# the 10/70 cross term contributes -2/7 and the outside term +90/4830.
TICKET_PER_WITHIN = 1 - 2 / 7 + 90 / 4830
# relative change of one pair's inclusion probability per unit of its coupling:
# its own term, minus the two rows' spill-over (36/78), plus the outside pairs.
ETA_PER_COUPLING = 1 - 36 / 78 + (18 * 17) / (78 * 77)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x = draw_matrix(last_issue=LAST_ISSUE)
    n = x.shape[0]
    null = calibrate_null(n, reps=2000, seed=155)

    chi2_obs = marginal_chi2(x)
    pidx_obs = pair_index(x)
    r_num, r_pair = split_half_r(x)

    # relative variance of one frequency / one pair count under the null
    v_num = (1 - P_NUM) / (n * P_NUM)
    v_pair = (1 - Q_PAIR) / (n * Q_PAIR)

    sd_eps_mom = math.sqrt(max(chi2_obs / null.chi2.mean() - 1, 0) * v_num)
    sd_eps_ub = upper_bound_sd(chi2_obs, float(np.quantile(null.chi2, 0.05)), 1 / v_num)
    # after removing main effects the noise variance of one interaction is
    # null_index * v_pair, so the index scales as 1 + sd_eta^2 / v_res
    v_res = float(null.pair_idx.mean()) * v_pair
    sd_eta_mom = math.sqrt(max(pidx_obs / null.pair_idx.mean() - 1, 0) * v_res)
    sd_eta_ub = upper_bound_sd(
        pidx_obs, float(np.quantile(null.pair_idx, 0.05)), 1 / v_res
    )

    tests = {
        "draws": n,
        "marginal": {
            "chi2": chi2_obs,
            "null_mean": float(null.chi2.mean()),
            "p_upper_mc": float((null.chi2 >= chi2_obs).mean()),
            "p_upper_chi2_79": float(stats.chi2.sf(chi2_obs, UNIVERSE - 1)),
            "split_half_r": r_num,
            "split_half_p_mc": float((np.abs(null.r_num) >= abs(r_num)).mean()),
            "sd_eps_mom": sd_eps_mom,
            "sd_eps_ub95": sd_eps_ub,
        },
        "pairs": {
            "index": pidx_obs,
            "null_mean": float(null.pair_idx.mean()),
            "null_sd": float(null.pair_idx.std()),
            "p_upper_mc": float((null.pair_idx >= pidx_obs).mean()),
            "split_half_r": r_pair,
            "split_half_p_mc": float((np.abs(null.r_pair) >= abs(r_pair)).mean()),
            "sd_eta_mom": sd_eta_mom,
            "sd_eta_ub95": sd_eta_ub,
        },
    }

    # propensity ceiling by exact model simulation
    grid = sorted({0.0, 0.005, 0.01, 0.015, round(sd_eps_ub, 4), 0.03})
    prop = [
        propensity_ceiling(s, n, reps=400, seed=1550 + i) for i, s in enumerate(grid)
    ]

    # pair ceiling, first order, on the real history and on null histories
    rng = np.random.default_rng(1551)
    dev = interaction_matrix(x)
    s_ticket, best_ticket = best_ticket_by_pairs(dev, rng)
    w_net, _ = best_partition_by_pairs(dev, rng)
    null_s, null_w = [], []
    for _ in range(40):
        d0 = interaction_matrix(uniform_history(n, rng))
        null_s.append(best_ticket_by_pairs(d0, rng, restarts=8)[0])
        null_w.append(best_partition_by_pairs(d0, rng, restarts=2)[0])
    shrink_ub = sd_eta_ub**2 / (sd_eta_ub**2 + v_res)
    pairs = {
        "best_ticket_obs_sum": s_ticket,
        "best_ticket": (best_ticket + 1).tolist(),
        "best_ticket_null_mean": float(np.mean(null_s)),
        "best_ticket_null_sd": float(np.std(null_s)),
        "best_partition_obs_sum": w_net,
        "best_partition_null_mean": float(np.mean(null_w)),
        "best_partition_null_sd": float(np.std(null_w)),
        "shrink_at_ub": shrink_ub,
        "ticket_gain_at_ub_first_order": math.exp(
            first_order_gain_per_sum(sd_eta_ub, v_res) * s_ticket
        )
        - 1,
        "net_gain_at_ub_first_order": first_order_gain_per_sum(sd_eta_ub, v_res)
        * w_net
        / N_TICKETS,
        "ticket_per_within": TICKET_PER_WITHIN,
        "eta_per_coupling": ETA_PER_COUPLING,
    }

    # the same rules inside a simulated world whose interactions sit at the bound
    pair_sim = [
        pair_model_simulation(
            sd, n, reps=80, seed=1552 + i, null_index=float(null.pair_idx.mean())
        )
        for i, sd in enumerate(
            (0.0, sd_eta_mom / ETA_PER_COUPLING, sd_eta_ub / ETA_PER_COUPLING)
        )
    ]

    payload = {
        "tests": tests,
        "propensity_ceiling": prop,
        "pair_ceiling": pairs,
        "pair_model_simulation": pair_sim,
    }
    (OUT / "ceiling.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
