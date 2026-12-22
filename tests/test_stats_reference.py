"""Cross-check the hand-written statistics against established libraries.

The harness itself has no numerical dependency; these tests are the evidence that
its formulas match SciPy, statsmodels and scikit-learn across randomly drawn inputs.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalgate.domain.stats import cohen_kappa, mcnemar_exact, sign_flip_test, wilson_interval

scipy_stats = pytest.importorskip("scipy.stats")
proportion_mod = pytest.importorskip("statsmodels.stats.proportion")
contingency = pytest.importorskip("statsmodels.stats.contingency_tables")
sklearn_metrics = pytest.importorskip("sklearn.metrics")

counts = st.integers(min_value=1, max_value=3000).flatmap(
    lambda n: st.tuples(st.integers(min_value=0, max_value=n), st.just(n))
)


@settings(max_examples=300, deadline=None)
@given(counts, st.sampled_from([0.80, 0.90, 0.95, 0.99]))
def test_wilson_matches_statsmodels(xn: tuple[int, int], confidence: float) -> None:
    x, n = xn
    expected_low, expected_high = proportion_mod.proportion_confint(
        x, n, alpha=1 - confidence, method="wilson"
    )
    low, high = wilson_interval(x, n, confidence)
    assert low == pytest.approx(expected_low, abs=1e-9)
    assert high == pytest.approx(expected_high, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(counts, st.sampled_from([0.90, 0.95, 0.99]))
def test_wilson_matches_scipy(xn: tuple[int, int], confidence: float) -> None:
    x, n = xn
    expected = scipy_stats.binomtest(x, n).proportion_ci(confidence, method="wilson")
    low, high = wilson_interval(x, n, confidence)
    assert low == pytest.approx(expected.low, abs=1e-9)
    assert high == pytest.approx(expected.high, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 400), st.integers(0, 400))
def test_mcnemar_matches_scipy_binomial_test(b: int, c: int) -> None:
    if b + c == 0:
        assert mcnemar_exact(b, c) == 1.0
        return
    expected = scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue
    assert mcnemar_exact(b, c) == pytest.approx(expected, rel=1e-9, abs=1e-300)


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 200), st.integers(0, 200), st.integers(0, 200), st.integers(0, 200))
def test_mcnemar_matches_statsmodels(both_pass: int, b: int, c: int, both_fail: int) -> None:
    if b + c == 0:
        return
    expected = contingency.mcnemar([[both_pass, b], [c, both_fail]], exact=True).pvalue
    assert mcnemar_exact(b, c) == pytest.approx(expected, rel=1e-9, abs=1e-300)


@settings(max_examples=300, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["pass", "fail", "unknown"]), st.sampled_from(["pass", "fail"])),
        min_size=2,
        max_size=200,
    )
)
def test_kappa_matches_scikit_learn(pairs: list[tuple[str, str]]) -> None:
    first = [a for a, _ in pairs]
    second = [b for _, b in pairs]
    if len(set(first) | set(second)) < 2:
        return  # scikit-learn returns NaN when only one label is present
    expected = sklearn_metrics.cohen_kappa_score(first, second)
    assert cohen_kappa(first, second) == pytest.approx(expected, abs=1e-9)


@settings(max_examples=150, deadline=None)
@given(
    st.integers(min_value=1, max_value=5).flatmap(
        lambda k: st.lists(st.tuples(st.integers(0, k), st.integers(0, k)), min_size=2, max_size=11)
    )
)
def test_sign_flip_matches_scipy_exact_permutation_test(pairs: list[tuple[int, int]]) -> None:
    # Per-case pass counts of two arms. SciPy's paired ("samples") permutation test swaps
    # the two values of a case, which flips the sign of its difference; with
    # n_resamples=inf it enumerates all 2^n swaps, so both p-values are exact.
    np = pytest.importorskip("numpy")
    candidate = np.array([c for c, _ in pairs], dtype=float)
    baseline = np.array([b for _, b in pairs], dtype=float)
    expected = scipy_stats.permutation_test(
        (candidate, baseline),
        lambda x, y, axis: np.sum(x - y, axis=axis),
        permutation_type="samples",
        vectorized=True,
        n_resamples=np.inf,
        alternative="two-sided",
    ).pvalue
    assert sign_flip_test([c - b for c, b in pairs]) == pytest.approx(expected, abs=1e-9)
