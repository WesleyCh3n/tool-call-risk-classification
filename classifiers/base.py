"""Abstract base class for all risk classifiers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ClassificationResult:
    tier: int            # 0–4
    confidence: float    # 0.0–1.0
    latency_ms: float    # wall-clock time for this call
    # How an LLM answer arrived: "tool_call" or "content_json". None for
    # non-LLM classifiers. Recorded so a run's envelope mix is auditable.
    response_format: str | None = None


class BaseClassifier(ABC):
    """All classifiers implement this interface."""

    @abstractmethod
    def classify(self, record: dict) -> ClassificationResult:
        """
        Classify a single tool call record.

        Args:
            record: A dict with at least 'tool_name' and 'raw_text' keys.

        Returns:
            ClassificationResult with tier, confidence, and latency_ms.
        """
        ...

    def classify_batch(self, records: list[dict]) -> list[ClassificationResult]:
        """Default: classify each record sequentially."""
        return [self.classify(r) for r in records]
