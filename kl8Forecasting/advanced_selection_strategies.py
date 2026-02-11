#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced Selection Strategies for KL8 Lottery Prediction

This module implements the strategies described in PREDICTION_ANALYSIS_REPORT_V2.md v3.0.

Core strategies:
1. Hierarchical Selection (Core + Extension)
2. Information-Theoretic Fusion (Entropy-weighted)
3. Dynamic Bayesian Updating
4. Zone-Balanced Ensemble
5. Multi-Objective Pareto Selection

Mathematical Foundation:
- Universe: Omega = {1, 2, ..., 80}
- Drawn set: D subset of Omega, |D| = 20
- Selection set: S subset of Omega, |S| = k
- Hit count: H = |S ∩ D|
- Baseline hit rate: 20/80 = 25%
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Callable
import numpy as np
import pandas as pd


@dataclass
class SelectionResult:
    """Result container for selection strategies."""
    core_numbers: Set[int]
    extension_numbers: Set[int]
    full_selection: Set[int]
    scores: Dict[int, float]
    metadata: Dict[str, any] = field(default_factory=dict)

    @property
    def pool_size(self) -> int:
        return len(self.full_selection)


class AdvancedSelector:
    """
    Advanced number selection using multi-strategy ensemble.

    This class implements the strategies from the v3.0 analysis report.
    """

    ZONES = [(1, 20), (21, 40), (41, 60), (61, 80)]

    def __init__(
        self,
        quantile_predictions: Dict[str, Set[int]],
        model_predictions: Dict[str, Set[int]],
        historical_draws: Optional[List[Set[int]]] = None,
    ):
        """
        Initialize the selector.

        Args:
            quantile_predictions: {quantile_name: set of predicted numbers}
                e.g., {"0.2": {1, 5, 12, ...}, "0.8": {3, 7, 15, ...}}
            model_predictions: {model_name: set of predicted numbers}
                e.g., {"WeightedEnsemble": {...}, "RecursiveTabular": {...}}
            historical_draws: List of recent draw sets for Bayesian updating
        """
        self.quantile_preds = quantile_predictions
        self.model_preds = model_predictions
        self.historical_draws = historical_draws or []

        self._compute_base_scores()

    def _compute_base_scores(self) -> None:
        """Compute frequency-based scores for all numbers."""
        self.frequency_scores = Counter()

        for nums in self.quantile_preds.values():
            self.frequency_scores.update(nums)

        for nums in self.model_preds.values():
            self.frequency_scores.update(nums)

    # ========== Strategy 1: Hierarchical Selection ==========

    def hierarchical_selection(
        self,
        core_size: int = 8,
        total_size: int = 32,
        core_quantiles: Tuple[str, str] = ("0.2", "0.8"),
        min_model_consensus: int = 6,
    ) -> SelectionResult:
        """
        Hierarchical selection with Core + Extension architecture.

        Core Layer: High-density intersection + model consensus
        Extension Layer: Pareto-optimal unions with frequency ranking

        Args:
            core_size: Target number of core selections
            total_size: Target total selection size
            core_quantiles: Quantile pair for intersection
            min_model_consensus: Minimum models for consensus inclusion

        Returns:
            SelectionResult with core and extension numbers
        """
        # Step 1: Build core from quantile intersection
        q_low, q_high = core_quantiles
        intersection = self.quantile_preds.get(q_low, set()) & \
                       self.quantile_preds.get(q_high, set())

        # Step 2: Augment with model consensus
        model_consensus = self._get_model_consensus(min_model_consensus)

        # Merge core candidates
        core_candidates = list(intersection | model_consensus)
        core_candidates.sort(key=lambda x: -self.frequency_scores.get(x, 0))
        core = set(core_candidates[:core_size])

        # Step 3: Build extension from high-performing unions
        extension_pool = set()
        high_perf_quantiles = ["0.5", "0.6", "0.7"]
        for q in high_perf_quantiles:
            extension_pool |= self.quantile_preds.get(q, set())

        # Add model predictions with moderate threshold
        extension_pool |= self._get_model_consensus(4)

        # Remove core numbers
        extension_pool -= core

        # Rank by frequency and zone balance
        extension = self._zone_balanced_selection(
            extension_pool,
            total_size - len(core),
            exclude=core
        )

        full = core | extension

        return SelectionResult(
            core_numbers=core,
            extension_numbers=extension,
            full_selection=full,
            scores=dict(self.frequency_scores),
            metadata={
                "strategy": "hierarchical",
                "intersection_size": len(intersection),
                "consensus_size": len(model_consensus),
            }
        )

    def _get_model_consensus(self, min_models: int) -> Set[int]:
        """Get numbers predicted by at least min_models models."""
        counter = Counter()
        for nums in self.model_preds.values():
            counter.update(nums)
        return {n for n, c in counter.items() if c >= min_models}

    # ========== Strategy 2: Information-Theoretic Fusion ==========

    def entropy_weighted_selection(
        self,
        total_size: int = 32,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
    ) -> SelectionResult:
        """
        Entropy-weighted selection prioritizing consistent predictions.

        Lower entropy = more consistent = more reliable

        Args:
            total_size: Target selection size
            alpha: Weight for frequency score
            beta: Weight for quantile consistency (1 - H_q)
            gamma: Weight for model consistency (1 - H_m)

        Returns:
            SelectionResult with entropy-weighted selections
        """
        scores = {}

        # Pre-compute normalization
        max_freq = max(self.frequency_scores.values()) if self.frequency_scores else 1

        for num in range(1, 81):
            # Frequency score
            freq_score = self.frequency_scores.get(num, 0) / max_freq

            # Quantile entropy (lower = more consistent)
            q_probs = self._compute_quantile_probs(num)
            q_entropy = self._entropy(q_probs)
            q_consistency = 1.0 - q_entropy / math.log(len(self.quantile_preds) + 1)

            # Model entropy
            m_probs = self._compute_model_probs(num)
            m_entropy = self._entropy(m_probs)
            m_consistency = 1.0 - m_entropy / math.log(len(self.model_preds) + 1)

            scores[num] = alpha * freq_score + beta * q_consistency + gamma * m_consistency

        # Select top scores with zone balancing
        selected = self._zone_balanced_selection(
            set(range(1, 81)),
            total_size,
            score_func=lambda n: scores.get(n, 0)
        )

        # Identify core (top 25%)
        sorted_selected = sorted(selected, key=lambda x: -scores.get(x, 0))
        core = set(sorted_selected[:max(4, total_size // 4)])
        extension = selected - core

        return SelectionResult(
            core_numbers=core,
            extension_numbers=extension,
            full_selection=selected,
            scores=scores,
            metadata={
                "strategy": "entropy_weighted",
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
            }
        )

    def _compute_quantile_probs(self, num: int) -> List[float]:
        """Compute occurrence probability across quantiles."""
        probs = []
        for q_nums in self.quantile_preds.values():
            probs.append(1.0 if num in q_nums else 0.0)
        return probs

    def _compute_model_probs(self, num: int) -> List[float]:
        """Compute occurrence probability across models."""
        probs = []
        for m_nums in self.model_preds.values():
            probs.append(1.0 if num in m_nums else 0.0)
        return probs

    @staticmethod
    def _entropy(probs: List[float]) -> float:
        """Compute entropy of probability distribution."""
        if not probs:
            return 0.0
        total = sum(probs)
        if total == 0:
            return 0.0
        normalized = [p / total for p in probs if p > 0]
        return -sum(p * math.log(p) for p in normalized if p > 0)

    # ========== Strategy 3: Dynamic Bayesian Updating ==========

    def bayesian_selection(
        self,
        total_size: int = 32,
        decay: float = 0.95,
        prior_weight: float = 0.4,
    ) -> SelectionResult:
        """
        Selection with Bayesian posterior updating from historical draws.

        Args:
            total_size: Target selection size
            decay: Exponential decay factor for priors
            prior_weight: Weight for Bayesian posterior in final score

        Returns:
            SelectionResult with Bayesian-updated selections
        """
        # Initialize Beta priors
        alpha_prior = {n: 1.0 for n in range(1, 81)}
        beta_prior = {n: 1.0 for n in range(1, 81)}

        # Update with historical draws
        for draw_set in self.historical_draws:
            for n in range(1, 81):
                alpha_prior[n] *= decay
                beta_prior[n] *= decay
                if n in draw_set:
                    alpha_prior[n] += 1.0
                else:
                    beta_prior[n] += 1.0

        # Compute posterior probabilities
        posterior_probs = {}
        for n in range(1, 81):
            total = alpha_prior[n] + beta_prior[n]
            posterior_probs[n] = alpha_prior[n] / total if total > 0 else 0.25

        # Combine with model predictions
        max_freq = max(self.frequency_scores.values()) if self.frequency_scores else 1
        final_scores = {}

        for n in range(1, 81):
            model_score = self.frequency_scores.get(n, 0) / max_freq
            final_scores[n] = (1 - prior_weight) * model_score + prior_weight * posterior_probs[n]

        # Select with zone balancing
        selected = self._zone_balanced_selection(
            set(range(1, 81)),
            total_size,
            score_func=lambda x: final_scores.get(x, 0)
        )

        sorted_selected = sorted(selected, key=lambda x: -final_scores.get(x, 0))
        core = set(sorted_selected[:max(4, total_size // 4)])

        return SelectionResult(
            core_numbers=core,
            extension_numbers=selected - core,
            full_selection=selected,
            scores=final_scores,
            metadata={
                "strategy": "bayesian",
                "decay": decay,
                "prior_weight": prior_weight,
                "historical_days": len(self.historical_draws),
            }
        )

    # ========== Strategy 4: Zone-Balanced Selection ==========

    def _zone_balanced_selection(
        self,
        candidates: Set[int],
        target_size: int,
        exclude: Optional[Set[int]] = None,
        score_func: Optional[Callable[[int], float]] = None,
    ) -> Set[int]:
        """
        Select numbers with balanced zone distribution.

        Ensures coverage across all four zones [1-20, 21-40, 41-60, 61-80].

        Args:
            candidates: Pool of candidate numbers
            target_size: Number of selections to make
            exclude: Numbers to exclude from selection
            score_func: Custom scoring function (default: frequency score)

        Returns:
            Balanced selection set
        """
        exclude = exclude or set()
        candidates = candidates - exclude

        if score_func is None:
            score_func = lambda n: self.frequency_scores.get(n, 0)

        # Sort candidates by score
        ranked = sorted(candidates, key=score_func, reverse=True)

        selected = set()
        zone_counts = {i: 0 for i in range(4)}
        target_per_zone = max(1, target_size // 4)

        # First pass: fill zones evenly
        for num in ranked:
            if len(selected) >= target_size:
                break
            zone_idx = (num - 1) // 20
            if zone_counts[zone_idx] < target_per_zone:
                selected.add(num)
                zone_counts[zone_idx] += 1

        # Second pass: fill remaining slots
        for num in ranked:
            if len(selected) >= target_size:
                break
            if num not in selected:
                selected.add(num)

        return selected

    # ========== Strategy 5: Multi-Objective Pareto ==========

    def pareto_selection(
        self,
        pool_sizes: List[int] = None,
    ) -> List[SelectionResult]:
        """
        Generate Pareto front of selections for different pool sizes.

        Each point represents a different trade-off between:
        - Objective 1: Maximize expected hits
        - Objective 2: Minimize pool size

        Args:
            pool_sizes: List of pool sizes to evaluate

        Returns:
            List of SelectionResults on the Pareto front
        """
        if pool_sizes is None:
            pool_sizes = [15, 20, 25, 30, 35, 40]

        results = []
        for k in pool_sizes:
            result = self.hierarchical_selection(
                core_size=max(4, k // 4),
                total_size=k,
            )
            results.append(result)

        return results

    # ========== Ensemble Method ==========

    def ensemble_selection(
        self,
        total_size: int = 32,
        strategies: List[str] = None,
    ) -> SelectionResult:
        """
        Combine multiple strategies via voting ensemble.

        Each strategy votes for its selected numbers.
        Final selection based on vote count + tie-breaking by frequency.

        Args:
            total_size: Target selection size
            strategies: List of strategies to combine
                Options: "hierarchical", "entropy", "bayesian"

        Returns:
            Ensemble SelectionResult
        """
        if strategies is None:
            strategies = ["hierarchical", "entropy", "bayesian"]

        votes = Counter()
        strategy_results = {}

        # Run each strategy
        for strat in strategies:
            if strat == "hierarchical":
                result = self.hierarchical_selection(total_size=total_size)
            elif strat == "entropy":
                result = self.entropy_weighted_selection(total_size=total_size)
            elif strat == "bayesian":
                result = self.bayesian_selection(total_size=total_size)
            else:
                continue

            strategy_results[strat] = result
            votes.update(result.full_selection)

        # Select by vote count, then by frequency
        candidates = sorted(
            votes.keys(),
            key=lambda n: (votes[n], self.frequency_scores.get(n, 0)),
            reverse=True
        )

        selected = self._zone_balanced_selection(
            set(candidates),
            total_size,
            score_func=lambda n: votes[n] * 100 + self.frequency_scores.get(n, 0)
        )

        # Core = numbers in all strategies
        core = set()
        for n in selected:
            if votes[n] == len(strategies):
                core.add(n)

        return SelectionResult(
            core_numbers=core,
            extension_numbers=selected - core,
            full_selection=selected,
            scores={n: float(votes[n]) for n in selected},
            metadata={
                "strategy": "ensemble",
                "component_strategies": strategies,
                "vote_distribution": dict(votes.most_common(20)),
            }
        )


# ========== Utility Functions ==========

def compute_expected_hits(selection: Set[int], hit_rate: float = 0.25) -> float:
    """
    Compute expected hit count for a selection.

    Under null hypothesis: E[H] = k * 0.25
    """
    return len(selection) * hit_rate


def compute_hit_probability(k: int, h: int) -> float:
    """
    Compute P(H = h) under hypergeometric distribution.

    P(H = h) = C(20, h) * C(60, k-h) / C(80, k)
    """
    from math import comb
    if h < 0 or h > min(k, 20) or k - h > 60 or k - h < 0:
        return 0.0
    return comb(20, h) * comb(60, k - h) / comb(80, k)


def compute_prob_exceeds_threshold(k: int, threshold: int) -> float:
    """
    Compute P(H > threshold) for selection size k.

    Useful for answering: "What's the probability of getting >10 hits?"
    """
    prob = 0.0
    for h in range(threshold + 1, min(k, 20) + 1):
        prob += compute_hit_probability(k, h)
    return prob


def theoretical_minimum_pool_for_target(
    target_hits: int,
    hit_rate: float = 0.25,
) -> int:
    """
    Compute minimum pool size to achieve expected hits >= target.

    k_min = ceil(target / hit_rate)
    """
    return math.ceil(target_hits / hit_rate)


# ========== Main Entry Point ==========

def select_numbers(
    quantile_predictions: Dict[str, Set[int]],
    model_predictions: Dict[str, Set[int]],
    historical_draws: Optional[List[Set[int]]] = None,
    strategy: str = "ensemble",
    total_size: int = 32,
    **kwargs
) -> SelectionResult:
    """
    Main entry point for number selection.

    Args:
        quantile_predictions: Quantile-level predictions
        model_predictions: Model-level predictions
        historical_draws: Recent historical draw sets
        strategy: Selection strategy to use
            Options: "hierarchical", "entropy", "bayesian", "ensemble"
        total_size: Target pool size
        **kwargs: Additional strategy-specific parameters

    Returns:
        SelectionResult with selected numbers
    """
    selector = AdvancedSelector(
        quantile_predictions,
        model_predictions,
        historical_draws,
    )

    if strategy == "hierarchical":
        return selector.hierarchical_selection(total_size=total_size, **kwargs)
    elif strategy == "entropy":
        return selector.entropy_weighted_selection(total_size=total_size, **kwargs)
    elif strategy == "bayesian":
        return selector.bayesian_selection(total_size=total_size, **kwargs)
    elif strategy == "ensemble":
        return selector.ensemble_selection(total_size=total_size, **kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


if __name__ == "__main__":
    # Example usage
    print("Advanced Selection Strategies for KL8")
    print("=" * 50)

    # Example predictions (would come from actual model output)
    quantile_preds = {
        "0.2": {3, 7, 12, 25, 33, 41, 55, 62, 71, 78, 15, 22, 38, 45, 52, 68, 74, 79, 8, 19},
        "0.5": {5, 11, 18, 27, 35, 44, 51, 60, 69, 76, 14, 23, 39, 46, 53, 67, 72, 80, 9, 20},
        "0.8": {7, 14, 21, 30, 38, 47, 54, 63, 72, 79, 12, 25, 33, 41, 55, 62, 71, 78, 3, 15},
    }

    model_preds = {
        "WeightedEnsemble": {5, 12, 19, 28, 36, 45, 52, 61, 70, 77, 3, 15, 25, 38, 48, 55, 62, 72, 79, 8},
        "RecursiveTabular": {7, 14, 21, 30, 38, 47, 54, 63, 72, 79, 3, 12, 25, 33, 41, 55, 62, 71, 78, 15},
        "SeasonalNaive": {5, 11, 18, 27, 35, 44, 51, 60, 69, 76, 14, 23, 39, 46, 53, 67, 72, 80, 9, 20},
    }

    result = select_numbers(
        quantile_preds,
        model_preds,
        strategy="ensemble",
        total_size=32,
    )

    print(f"\nCore Numbers ({len(result.core_numbers)}): {sorted(result.core_numbers)}")
    print(f"Extension Numbers ({len(result.extension_numbers)}): {sorted(result.extension_numbers)}")
    print(f"Full Selection ({result.pool_size}): {sorted(result.full_selection)}")
    print(f"\nExpected hits (baseline 25%): {compute_expected_hits(result.full_selection):.1f}")
    print(f"P(H > 10) with {result.pool_size} numbers: {compute_prob_exceeds_threshold(result.pool_size, 10):.2%}")
    print(f"Theoretical minimum pool for E[H] >= 10: {theoretical_minimum_pool_for_target(10)}")
