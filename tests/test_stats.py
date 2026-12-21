from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evalgate.domain.stats import (
    cohen_kappa,
    mcnemar_exact,
    min_detectable_drop,
    proportion,
    sign_flip_test,
    wilson_interval,
)

counts = st.integers(min_value=1, max_value=2000).flatmap(
    lambda n: st.tuples(st.integers(min_value=0, max_value=n), st.just(n))
)


def test_wilson_zero_successes_has_closed_form() -> None:
    # With x = 0 the upper bound reduces to z^2 / (n + z^2).
    z2 = 1.959963984540054**2
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(z2 / (10 + z2), abs=1e-12)


def test_wilson_is_not_degenerate_at_a_perfect_score() -> None:
    low, high = wilson_interval(60, 60)
    assert high == 1.0
    assert 0.93 < low < 0.95, "a perfect score on 60 cases still leaves about 6 points of doubt"


def test_wilson_empty_sample_is_uninformative() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize(("x", "n"), [(-1, 10), (11, 10), (0, -1)])
def test_wilson_rejects_impossible_counts(x: int, n: int) -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(x, n)


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_wilson_rejects_bad_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(5, 10, confidence)


@given(counts)
def test_wilson_brackets_the_point_estimate(xn: tuple[int, int]) -> None:
    x, n = xn
    low, high = wilson_interval(x, n)
    assert 0.0 <= low <= x / n <= high <= 1.0


@given(counts)
def test_wilson_is_symmetric_under_relabeling(xn: tuple[int, int]) -> None:
    x, n = xn
    low, high = wilson_interval(x, n)
    mirrored_low, mirrored_high = wilson_interval(n - x, n)
    assert low == pytest.approx(1 - mirrored_high, abs=1e-12)
    assert high == pytest.approx(1 - mirrored_low, abs=1e-12)


@given(st.integers(min_value=1, max_value=500))
def test_wilson_narrows_as_the_sample_grows(n: int) -> None:
    def width(m: int) -> float:
        low, high = wilson_interval(m // 2, m)
        return high - low

    assert width(4 * n) < width(n)


def test_proportion_bundles_rate_and_interval() -> None:
    p = proportion(52, 60)
    assert p.rate == pytest.approx(52 / 60)
    assert (p.low, p.high) == wilson_interval(52, 60)
    assert proportion(0, 0).rate == 0.0


def test_mcnemar_hand_computed() -> None:
    # n = 10 discordant, min = 1: 2 * (C(10,0) + C(10,1)) / 2^10 = 22 / 1024.
    assert mcnemar_exact(1, 9) == pytest.approx(22 / 1024)


def test_mcnemar_no_discordant_pairs() -> None:
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_balanced_is_one() -> None:
    assert mcnemar_exact(5, 5) == 1.0


def test_mcnemar_rejects_negative_counts() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        mcnemar_exact(-1, 3)


@given(st.integers(0, 300), st.integers(0, 300))
def test_mcnemar_is_a_symmetric_probability(b: int, c: int) -> None:
    p = mcnemar_exact(b, c)
    assert 0.0 < p <= 1.0
    assert p == mcnemar_exact(c, b)


def test_mcnemar_handles_large_counts_without_overflow() -> None:
    # 5,100 discordant pairs means 2^5100, far past float range; integers keep it exact.
    assert 0.0 <= mcnemar_exact(100, 5000) < 1e-300


def test_kappa_hand_computed() -> None:
    # Observed 0.75; expected 0.5 * 0.25 + 0.5 * 0.75 = 0.5; kappa = 0.25 / 0.5.
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)


def test_kappa_perfect_and_degenerate() -> None:
    assert cohen_kappa(["a", "b"], ["a", "b"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0


def test_kappa_chance_level_is_zero() -> None:
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)


def test_kappa_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="different counts"):
        cohen_kappa([1], [1, 0])
    with pytest.raises(ValueError, match="at least one"):
        cohen_kappa([], [])


@given(st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=200))
def test_kappa_is_bounded_and_symmetric(pairs: list[tuple[bool, bool]]) -> None:
    first = [a for a, _ in pairs]
    second = [b for _, b in pairs]
    kappa = cohen_kappa(first, second)
    assert -1.0 - 1e-9 <= kappa <= 1.0 + 1e-9
    assert math.isclose(kappa, cohen_kappa(second, first), abs_tol=1e-12)


def test_min_detectable_drop_hand_computed() -> None:
    # (z_0.975 + z_0.80) * sqrt(0.10 / 60) = 2.801585 * 0.040825
    assert min_detectable_drop(60, 0.10, 0.05) == pytest.approx(0.114374, abs=1e-6)
    # Four times the cases halves the detectable drop.
    assert min_detectable_drop(240, 0.10, 0.05) == pytest.approx(0.114374 / 2, abs=1e-6)


@given(
    st.integers(min_value=10, max_value=5000),
    st.floats(min_value=0.01, max_value=1.0),
    st.floats(min_value=0.05, max_value=0.5),
)
def test_min_detectable_drop_inverts_connors_sample_size(n: int, psi: float, drop: float) -> None:
    # Connor's leading-order sample size for drop d is n = z^2 * psi / d^2; plugging the
    # detectable drop back in must give n again.
    d = min_detectable_drop(n, psi, 0.05)
    z = 1.959963984540054 + 0.8416212335729143
    assert z * z * psi / (d * d) == pytest.approx(n, rel=1e-9)


@pytest.mark.parametrize(
    ("n", "psi", "alpha", "power"),
    [
        (0, 0.1, 0.05, 0.8),
        (60, 0.0, 0.05, 0.8),
        (60, 1.5, 0.05, 0.8),
        (60, 0.1, 1.0, 0.8),
        (60, 0.1, 0.05, 0.0),
    ],
)
def test_min_detectable_drop_validates(n: int, psi: float, alpha: float, power: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        min_detectable_drop(n, psi, alpha, power)


def test_sign_flip_test_hand_computed() -> None:
    # Differences 2 and 1: the four sign assignments total 3, 1, -1, -3. Only +-3 are as
    # extreme as the observed 3, so p = 2/4.
    assert sign_flip_test([2, 1, 0]) == pytest.approx(0.5)
    assert sign_flip_test([0, 0]) == 1.0
    assert sign_flip_test([-1] * 6) == pytest.approx(2 / 64)


@given(st.integers(min_value=0, max_value=60), st.integers(min_value=0, max_value=60))
def test_sign_flip_with_one_run_is_exact_mcnemar(b: int, c: int) -> None:
    assert sign_flip_test([-1] * b + [1] * c + [0] * 5) == pytest.approx(mcnemar_exact(b, c))


@given(st.lists(st.integers(min_value=-5, max_value=5), min_size=1, max_size=200))
def test_sign_flip_is_a_valid_symmetric_p_value(differences: list[int]) -> None:
    p = sign_flip_test(differences)
    assert 0.0 < p <= 1.0
    assert p == pytest.approx(sign_flip_test([-d for d in differences]))
