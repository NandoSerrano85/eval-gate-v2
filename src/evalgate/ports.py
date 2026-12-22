"""Ports: the two interfaces the harness depends on.

Anything that can classify an email is a ``TaskSystem``; anything that can grade a reply
draft is a ``Judge``. The domain never imports an adapter, so swapping a keyword
baseline for an LLM, or one vendor for another, touches no grading or gate code.
"""

from __future__ import annotations

from typing import Protocol

from evalgate.domain.models import Prediction, Verdict, Winner


class FatalSystemError(RuntimeError):
    """A failure that makes the whole run meaningless (bad API key, unknown model).

    Adapters raise this to stop the run. Any *other* exception from ``predict`` is
    caught by the run, recorded as a ``crash:`` on that case, and scored as a failure,
    so one bad case cannot hide the rest and a flaky system cannot hide its crashes.
    """


class InfraError(RuntimeError):
    """The provider failed, not the system: a rate limit, a dropped connection, a 5xx
    that outlasted the client's retries, or a reply cut off at ``max_tokens``.

    The run records it as ``infra:`` on that case. It still scores as a failed case,
    but the gate treats a run with too many of them as invalid (exit 2) rather than as
    a regression (exit 1), so an outage is never mistaken for a worse system.
    """


class TaskSystem(Protocol):
    """The system under test."""

    name: str

    def predict(self, case_id: str, text: str) -> Prediction:
        """Classify one email.

        Should return a ``Prediction`` with ``error`` set for a bad model output. If it
        raises anyway, the run records a crash and scores the case as failed; raise
        ``FatalSystemError`` only to stop the whole run.
        """
        ...


class Judge(Protocol):
    """A grader for open-ended reply drafts."""

    name: str

    def grade(self, email: str, draft: str) -> Verdict:
        """Score one draft against the rubric."""
        ...

    def compare(self, email: str, first: str, second: str) -> Winner:
        """Say which of two drafts answers the email better."""
        ...
