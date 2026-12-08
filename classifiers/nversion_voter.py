"""
N-version voter for risk classification.

Treats independently designed classifiers (rules, random forest, Qwen3-8B,
Qwen3-32B) as N versions of the same specification and combines their
outputs with a voting strategy.

Different mechanisms can have complementary failures, but independence is
not guaranteed. Evaluate voting strategies on the same cached predictions
before attributing differences in performance to their decision rules.

Voting strategies
-----------------
majority  : tier with the most votes wins; ties broken by higher tier (fail-secure)
max       : always take the highest tier any classifier returns (most conservative)
weighted  : weighted vote (not used in the paper; weights are test-derived)
quorum    : escalate to max-tier if >= quorum_k classifiers flag Tier >= 3

Usage
-----
    from classifiers.rule_based import RuleBasedClassifier
    from classifiers.feature_ml import FeatureMLClassifier
    from classifiers.nversion_voter import NVersionVoter

    clfs = [
        ("rule_based",    RuleBasedClassifier()),
        ("feature_ml_rf", FeatureMLClassifier.load("rf")),
    ]
    voter = NVersionVoter(clfs, strategy="majority")
    result = voter.classify(record)
    print(result.tier, result.confidence, result.latency_ms)
"""

import concurrent.futures
import time
from collections import Counter

from classifiers.base import BaseClassifier, ClassificationResult

# ---------------------------------------------------------------------------
# Per-classifier weights from an earlier standard-test run. Used only by the
# "weighted" strategy, which is excluded from the paper's evaluation.
# ---------------------------------------------------------------------------
CLASSIFIER_WEIGHTS: dict[str, float] = {
    "rule_based":    0.30,
    "feature_ml_rf": 0.68,
    "feature_ml_lr": 0.55,
    "llm_small":     0.37,
    "llm_full":      0.34,
}


class NVersionVoter(BaseClassifier):
    """
    Implements N-Version Programming (NVP) for risk classification.

    Wraps N independently-designed classifiers, runs them in parallel,
    and combines their risk-tier predictions via a voting strategy.

    Args:
        classifiers : list of (name, BaseClassifier) pairs — the N versions.
        strategy    : one of "majority", "max", "weighted", "quorum".
        quorum_k    : minimum number of high-risk (Tier >= 3) votes required
                      to escalate to the maximum tier (quorum strategy only).
    """

    STRATEGIES = ("majority", "max", "weighted", "quorum")

    def __init__(
        self,
        classifiers: list[tuple[str, BaseClassifier]],
        strategy: str = "majority",
        quorum_k: int = 2,
    ) -> None:
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy {strategy!r}. Choose from: {self.STRATEGIES}"
            )
        self.classifiers = classifiers
        self.strategy = strategy
        self.quorum_k = quorum_k

    # ------------------------------------------------------------------
    # Public interface (implements BaseClassifier)
    # ------------------------------------------------------------------

    def classify(self, record: dict) -> ClassificationResult:
        """
        Run all N classifiers in parallel, combine via voting strategy.

        Returns a ClassificationResult where:
            tier       = the voted final tier
            confidence = fraction of classifiers that agree with the final tier
            latency_ms = wall-clock time for the full parallel call
        """
        t0 = time.perf_counter()
        individual = self._run_parallel(record)
        tiers = {name: r.tier for name, r in individual.items()}
        final_tier = self.vote_predictions(tiers)
        latency_ms = (time.perf_counter() - t0) * 1000

        agreement = (
            sum(1 for t in tiers.values() if t == final_tier) / len(tiers)
            if tiers else 0.0
        )
        return ClassificationResult(
            tier=final_tier,
            confidence=round(agreement, 4),
            latency_ms=round(latency_ms, 3),
        )

    def classify_with_breakdown(
        self, record: dict
    ) -> tuple[ClassificationResult, dict[str, ClassificationResult]]:
        """
        Same as classify() but also returns each individual classifier's result.
        Useful for E7 analysis and the live demo.

        Returns:
            (voted_result, {classifier_name: ClassificationResult, ...})
        """
        t0 = time.perf_counter()
        individual = self._run_parallel(record)
        tiers = {name: r.tier for name, r in individual.items()}
        final_tier = self.vote_predictions(tiers)
        latency_ms = (time.perf_counter() - t0) * 1000

        agreement = (
            sum(1 for t in tiers.values() if t == final_tier) / len(tiers)
            if tiers else 0.0
        )
        voted = ClassificationResult(
            tier=final_tier,
            confidence=round(agreement, 4),
            latency_ms=round(latency_ms, 3),
        )
        return voted, individual

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_parallel(
        self, record: dict
    ) -> dict[str, ClassificationResult]:
        """Run all classifiers concurrently, return name → result map."""
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(self.classifiers)
        ) as executor:
            future_to_name = {
                executor.submit(clf.classify, record): name
                for name, clf in self.classifiers
            }
            results: dict[str, ClassificationResult] = {}
            for future in concurrent.futures.as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    results[name] = future.result()
                except Exception as exc:
                    # Fail-secure: treat a crashed classifier as Tier 4
                    import sys
                    print(
                        f"[NVersionVoter] WARNING: {name} raised {exc!r} — "
                        f"defaulting to Tier 4 (fail-secure)",
                        file=sys.stderr,
                    )
                    results[name] = ClassificationResult(
                        tier=4, confidence=0.0, latency_ms=0.0
                    )
        return results

    def vote_predictions(self, tiers: dict[str, int]) -> int:
        """Combine cached tiers without making any classifier/model calls."""
        if not tiers:
            raise ValueError("Cannot vote without predictions")
        if any(type(t) is not int or t not in range(5) for t in tiers.values()):
            raise ValueError("Predictions must be integer tiers 0 through 4")

        if self.strategy == "max":
            # Most conservative: any single high vote blocks the call.
            # Best Tier-3/4 recall; highest false-positive rate.
            return max(tiers.values())

        if self.strategy == "majority":
            # Standard majority vote.
            # Ties broken by the higher tier (fail-secure).
            counts = Counter(tiers.values())
            max_count = max(counts.values())
            candidates = [t for t, c in counts.items() if c == max_count]
            return max(candidates)

        if self.strategy == "weighted":
            # Weight each vote by that classifier's E3 macro-F1.
            # Rewards more accurate classifiers; degrades gracefully if one is unavailable.
            scores: dict[int, float] = {}
            for name, tier in tiers.items():
                w = CLASSIFIER_WEIGHTS.get(name, 0.5)
                scores[tier] = scores.get(tier, 0.0) + w
            # Tie-break: higher tier wins (fail-secure)
            return max(scores, key=lambda t: (scores[t], t))

        if self.strategy == "quorum":
            # Escalate to the maximum tier if >= quorum_k classifiers flag Tier >= 3.
            # Otherwise fall back to majority vote.
            # Balances safety and false-positive rate via the quorum_k parameter.
            high_votes = sum(1 for t in tiers.values() if t >= 3)
            if high_votes >= self.quorum_k:
                return max(tiers.values())
            # Below quorum: use majority (tie-break high)
            counts = Counter(tiers.values())
            max_count = max(counts.values())
            candidates = [t for t, c in counts.items() if c == max_count]
            return max(candidates)

        # Should never reach here — constructor validates strategy
        raise ValueError(f"Unknown strategy: {self.strategy!r}")

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        names = [n for n, _ in self.classifiers]
        return (
            f"NVersionVoter(n={len(self.classifiers)}, "
            f"strategy={self.strategy!r}, "
            f"classifiers={names})"
        )
