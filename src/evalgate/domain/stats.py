"""The statistics behind every number the harness reports.

Standard library only, so the gate has no numerical dependency. Each function is
cross-checked against SciPy, statsmodels or scikit-learn in ``tests/test_stats_reference.py``.

References (full citations in ``docs/METHODS.md``):
- Wilson score interval: Wilson (1927); recommended for small n by Brown, Cai and
  DasGupta (2001).
- Exact McNemar test for paired classifier comparison: McNemar (1947); Dietterich (1998).
- Cohen's kappa for chance-corrected agreement: Cohen (1960).
- Sample size and detectable difference for McNemar's test: Connor (1987).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True, slots=True)
class Proportion:
    """A pass rate with its sample size and Wilson interval. Never report one without the other."""

    successes: int
    n: int
    low: float
    high: float

    @property
    def rate(self) -> float:
        """Point estimate; 0.0 for an empty sample."""
        return self.successes / self.n if self.n else 0.0


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred to the textbook (Wald) interval because Wald coverage is erratic at the
    sample sizes a hand-labeled golden set has, and Wald collapses to zero width at
    0% or 100%.

    Raises:
        ValueError: if ``n`` is negative, ``successes`` is outside ``[0, n]``, or
            ``confidence`` is outside ``(0, 1)``.
    """
    if n < 0 or not 0 <= successes <= max(n, 0):
        raise ValueError(f"need 0 <= successes <= n, got successes={successes}, n={n}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n == 0:
        return (0.0, 1.0)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low = 0.0 if successes == 0 else max(0.0, centre - margin)
    high = 1.0 if successes == n else min(1.0, centre + margin)
    return (low, high)


def proportion(successes: int, n: int, confidence: float = 0.95) -> Proportion:
    """Bundle a count with its Wilson interval."""
    low, high = wilson_interval(successes, n, confidence)
    return Proportion(successes=successes, n=n, low=low, high=high)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts.

    ``b`` and ``c`` are the cases where exactly one of the two paired runs passed.
    Under the null hypothesis that both runs are equally good, each discordant case is
    a fair coin flip, so the statistic is Binomial(b + c, 0.5). The exact form is used
    because the chi-square approximation is unreliable when ``b + c`` is small, which
    is the normal situation for a golden set of tens of cases.

    Returns 1.0 when there are no discordant cases.

    Raises:
        ValueError: if either count is negative.
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (1 << n)
    return min(1.0, 2.0 * tail)


def min_detectable_drop(n: int, discordance: float, alpha: float, power: float = 0.80) -> float:
    """Smallest pass-rate drop the paired test detects with the given power, approximately.

    For a paired comparison of ``n`` cases where a share ``discordance`` of cases differ
    between the two runs, the normal approximation to McNemar's test gives

        drop ~= (z_{1 - alpha/2} + z_{power}) * sqrt(discordance / n)

    (Connor 1987, dropping the second-order term). It answers "how large would a real
    drop have to be for this gate to notice it most of the time", which a p-value
    alone does not say. Approximate: it is a planning figure, not a test.

    Raises:
        ValueError: if ``n`` is below 1, ``discordance`` is outside ``(0, 1]``, or
            ``alpha`` or ``power`` is outside ``(0, 1)``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not 0.0 < discordance <= 1.0:
        raise ValueError(f"discordance must be in (0, 1], got {discordance}")
    for name, value in (("alpha", alpha), ("power", power)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")
    normal = NormalDist()
    z = normal.inv_cdf(1.0 - alpha / 2.0) + normal.inv_cdf(power)
    return z * math.sqrt(discordance / n)


def cohen_kappa(first: Sequence[Hashable], second: Sequence[Hashable]) -> float:
    """Cohen's kappa: agreement between two raters corrected for chance agreement.

    Raw agreement overstates a judge when one label dominates; kappa is reported
    beside it for that reason. Returns 1.0 when both raters use a single identical
    label throughout (expected agreement is 1 and the ratio is undefined).

    Raises:
        ValueError: if the sequences differ in length or are empty.
    """
    if len(first) != len(second):
        raise ValueError(f"raters labeled different counts: {len(first)} vs {len(second)}")
    n = len(first)
    if n == 0:
        raise ValueError("kappa needs at least one labeled item")
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    first_counts = Counter(first)
    second_counts = Counter(second)
    expected = sum(first_counts[label] * second_counts[label] for label in first_counts) / (n * n)
    if math.isclose(expected, 1.0):
        return 1.0
    return (observed - expected) / (1.0 - expected)
