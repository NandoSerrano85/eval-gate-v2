"""Replay predictions saved from an earlier run.

An online run costs money and can vary between calls. Saving its predictions and
replaying them lets CI re-grade the same outputs for free, and lets a grader change be
tested without touching the model. Recorded usage (tokens, latency, cost) is replayed
too, so the cost side of the gate works on a replay.

Repeated runs are replayed run by run: the n-th time a case is asked for, the
prediction recorded for run n is returned.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping

from evalgate.domain.models import Prediction


class RecordedSystem:
    """A ``TaskSystem`` that looks predictions up by case id and run index."""

    def __init__(
        self, predictions: Mapping[tuple[str, int], Prediction], name: str = "recorded"
    ) -> None:
        self._predictions = predictions
        self._asked: dict[str, int] = {}
        self._lock = threading.Lock()
        self.name = name

    def predict(self, case_id: str, text: str) -> Prediction:
        """Return the recorded prediction for this case's next run.

        Falls back to run 0 when fewer runs were recorded than are being replayed, and
        to a failed prediction when the case was never recorded.
        """
        with self._lock:
            run_index = self._asked.get(case_id, 0)
            self._asked[case_id] = run_index + 1
        recorded = self._predictions.get((case_id, run_index)) or self._predictions.get(
            (case_id, 0)
        )
        if recorded is None:
            return Prediction(intent=None, order_number=None, error="no recorded prediction")
        return recorded
