import math

import numpy as np
import pytest
from scipy.stats import binom, hypergeom

from assay.stats import (
    cohen_kappa,
    cp_lower,
    cp_upper,
    hypergeom_upper,
    jeffreys_rate,
    simultaneous_alphas,
    weighted_mean,
)


def test_cp_upper_known_values():
    assert cp_upper(0, 10, 0.05) == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-12)
    assert cp_upper(10, 10, 0.05) == 1.0
    assert cp_upper(0, 1, 0.1) == pytest.approx(0.9, abs=1e-12)
    # 1 - p**10 = 0.05  =>  p = 0.95 ** (1 / 10)
    assert cp_upper(9, 10, 0.05) == pytest.approx(0.95 ** (1 / 10), abs=1e-12)


def test_cp_upper_defines_smallest_u_with_cdf_at_most_alpha():
    for x, n, alpha in [(0, 5, 0.1), (2, 7, 0.05), (9, 12, 0.01), (3, 3, 0.2)]:
        u = cp_upper(x, n, alpha)
        if x < n:
            assert binom.cdf(x, n, u) == pytest.approx(alpha, abs=1e-9)
            assert binom.cdf(x, n, u + 1e-6) < alpha
        else:
            assert u == 1.0


def test_cp_upper_array_and_validation():
    xs = np.array([0, 5, 10])
    ns = np.array([10, 10, 10])
    alphas = np.array([0.05, 0.05, 0.2])
    out = cp_upper(xs, ns, alphas)
    assert isinstance(out, np.ndarray)
    assert out[0] == pytest.approx(cp_upper(0, 10, 0.05))
    assert out[1] == pytest.approx(cp_upper(5, 10, 0.05))
    assert out[2] == 1.0
    scalar_alpha = cp_upper(xs, ns, 0.05)
    assert scalar_alpha[1] == pytest.approx(cp_upper(5, 10, 0.05))

    with pytest.raises(ValueError):
        cp_upper(1, 0, 0.05)
    with pytest.raises(ValueError):
        cp_upper(3, 2, 0.05)
    with pytest.raises(ValueError):
        cp_upper(-1, 2, 0.05)
    with pytest.raises(ValueError):
        cp_upper(1, 2, 0.0)
    with pytest.raises(ValueError):
        cp_upper(1, 2, 1.0)
    with pytest.raises(ValueError):
        cp_upper(1, 2, float("nan"))
    with pytest.raises(ValueError):
        cp_upper(np.array([1, 2]), np.array([2, 3, 4]), 0.05)
    with pytest.raises(ValueError):
        cp_upper(np.array([1, 2]), np.array([2, 3]), np.array([0.05, 0.1, 0.2]))


def test_cp_lower_known_values_and_symmetry():
    assert cp_lower(0, 10, 0.05) == 0.0
    assert cp_lower(10, 10, 0.05) == pytest.approx(0.05 ** (1 / 10), abs=1e-12)
    for x, n, alpha in [(0, 6, 0.1), (2, 9, 0.05), (7, 7, 0.02), (4, 5, 0.1)]:
        assert cp_lower(x, n, alpha) == pytest.approx(1 - cp_upper(n - x, n, alpha), abs=1e-10)
    out = cp_lower(np.array([0, 4]), np.array([5, 5]), 0.05)
    assert out[0] == 0.0 and out[1] == pytest.approx(cp_lower(4, 5, 0.05))
    with pytest.raises(ValueError):
        cp_lower(1, 2, 1.5)
    with pytest.raises(ValueError):
        cp_lower(1, 0, 0.05)


def test_cp_upper_exact_coverage_small_n():
    alpha = 0.1
    taus = [i / 20 for i in range(21)]
    for n in range(1, 9):
        xs = np.arange(n + 1)
        limits = cp_upper(xs, np.full(n + 1, n), alpha)
        for tau in taus:
            probs = binom.pmf(xs, n, tau)
            fail = float(probs[limits < tau - 1e-12].sum())
            assert fail <= alpha + 1e-12, (n, tau, fail)


def _brute_hypergeom_upper(x: int, n: int, W: int, alpha: float) -> float:
    d_max = max(
        D for D in range(W + 1) if hypergeom.cdf(x, W, D, n) > alpha
    )
    return d_max / W


def test_hypergeom_upper_known_values():
    # Three draws without replacement from 29, two wrong. d_max = 28: with
    # D = 28, P(X <= 2) = 1 - C(28, 3) / C(29, 3) is above 0.10; with D = 29,
    # X = 3 surely and P(X <= 2) = 0.
    u = hypergeom_upper(2, 3, 29, 0.1)
    assert isinstance(u, float)
    assert u == pytest.approx(28 / 29, abs=1e-15)
    assert 1 - hypergeom.cdf(2, 29, 28, 3) > 0.1
    assert hypergeom.cdf(2, 29, 29, 3) == 0.0
    # x = n leaves nothing to bound.
    assert hypergeom_upper(3, 3, 29, 0.1) == 1.0
    assert hypergeom_upper(1, 1, 2, 0.05) == 1.0
    # auditing a single trace from a large stratum and finding it clean still
    # leaves almost the whole stratum open: P(clean draw | D = 94) = 0.06 > 0.05,
    # P(clean draw | D = 95) = 0.05 is not above alpha.
    assert hypergeom_upper(0, 1, 100, 0.05) == pytest.approx(0.94)
    # a fully audited stratum returns the observed share exactly.
    for x, W in [(0, 1), (0, 7), (3, 10), (10, 10), (1, 1000)]:
        assert hypergeom_upper(x, W, W, 0.05) == pytest.approx(x / W, abs=1e-15)
    # larger samples tighten the bound
    assert hypergeom_upper(0, 50, 1000, 0.05) < hypergeom_upper(0, 10, 1000, 0.05)
    assert hypergeom_upper(5, 100, 1000, 0.05) < hypergeom_upper(5, 20, 1000, 0.05)


def test_hypergeom_upper_matches_brute_force():
    for W, n, x, alpha in [
        (1, 1, 0, 0.05),
        (10, 5, 1, 0.05),
        (10, 5, 1, 0.5),
        (12, 4, 0, 0.1),
        (12, 4, 2, 0.1),
        (12, 12, 7, 0.1),
        (40, 3, 2, 0.025),
        (100, 20, 3, 0.05),
        (100, 20, 0, 0.01),
        (29, 3, 2, 0.1),
    ]:
        got = hypergeom_upper(x, n, W, alpha)
        assert got == pytest.approx(_brute_hypergeom_upper(x, n, W, alpha), abs=1e-15)


def test_hypergeom_upper_array_and_validation():
    xs = np.array([0, 5, 10, 10])
    ns = np.array([10, 10, 10, 10])
    Ws = np.array([20, 20, 20, 10])
    alphas = np.array([0.05, 0.05, 0.2, 0.2])
    out = hypergeom_upper(xs, ns, Ws, alphas)
    assert isinstance(out, np.ndarray)
    for i in range(4):
        assert out[i] == pytest.approx(hypergeom_upper(int(xs[i]), int(ns[i]), int(Ws[i]), float(alphas[i])))
    # alpha and W broadcast against x and n
    assert np.allclose(hypergeom_upper(xs, ns, Ws, 0.05), hypergeom_upper(xs, ns, Ws, np.full(4, 0.05)))
    two = hypergeom_upper(np.array([[0], [1]]), 3, np.array([10, 20, 30]), 0.05)
    assert two.shape == (2, 3)
    assert two[0, 0] == pytest.approx(hypergeom_upper(0, 3, 10, 0.05))
    assert two[1, 2] == pytest.approx(hypergeom_upper(1, 3, 30, 0.05))

    bad_inputs = [
        (1, 2, 0, 0.05),  # W = 0
        (1, 2, 1, 0.05),  # n > W
        (1, 2, 10.5, 0.05),  # non-integer W
        (1, 0, 10, 0.05),  # n = 0
        (1.5, 2, 10, 0.05),  # non-integer n
        (1, 1.5, 10, 0.05),  # non-integer x
        (-1, 2, 10, 0.05),
        (3, 2, 10, 0.05),  # x > n
        (1, 2, 10, 0.0),
        (1, 2, 10, 1.0),
        (1, 2, 10, float("nan")),
        (float("nan"), 2, 10, 0.05),
        (1, 2, float("inf"), 0.05),
    ]
    for args in bad_inputs:
        with pytest.raises(ValueError):
            hypergeom_upper(*args)
    with pytest.raises(ValueError):
        hypergeom_upper(np.array([0, 0]), np.array([2, 2, 2]), 10, 0.05)


def test_hypergeom_upper_controls_coverage_for_every_population():
    # For every finite population size, every true number of wrong traces D,
    # and every audit size, the probability that the limit falls below D / W
    # is at most alpha.
    for W in range(1, 13):
        for n in range(1, W + 1):
            xs = np.arange(n + 1)
            for alpha in (0.05, 0.2):
                limits = hypergeom_upper(xs, np.full(n + 1, n), W, alpha)
                for D in range(W + 1):
                    tau = D / W
                    probs = hypergeom.pmf(xs, W, D, n)
                    fail = float(probs[limits < tau - 1e-12].sum())
                    assert fail <= alpha + 1e-12, (W, n, D, alpha, fail)


def test_binomial_limit_is_not_conservative_without_replacement():
    # A counterexample to using the binomial Clopper-Pearson limit on a
    # finite population: W = 29, D = 28 wrong, audit n = 3, observe x = 2.
    # The binomial limit is 0.965489, just below 28/29 = 0.965517, and its
    # coverage at tau = 28/29 is P(X >= 3) + P(X <= x_u) where x_u is the
    # largest x whose limit is below tau.
    W, D, n, alpha = 29, 28, 3, 0.1
    tau = D / W
    cp = cp_upper(np.arange(n + 1), np.full(n + 1, n), alpha)
    hyper = hypergeom_upper(np.arange(n + 1), n, W, alpha)
    cp_fail = float(hypergeom.pmf(np.arange(n + 1), W, D, n)[cp < tau - 1e-12].sum())
    hyper_fail = float(hypergeom.pmf(np.arange(n + 1), W, D, n)[hyper < tau - 1e-12].sum())
    assert cp[2] < tau
    assert cp_fail > alpha
    assert hyper[2] == pytest.approx(tau, abs=1e-15)
    assert hyper_fail <= alpha + 1e-12


def test_simultaneous_alphas():
    b = simultaneous_alphas(4, 0.1, "bonferroni")
    assert np.allclose(b, 0.025)
    s = simultaneous_alphas(4, 0.1, "sidak")
    assert np.allclose(s, 1 - 0.9 ** 0.25)
    assert 1 - (1 - 0.1 / 4) ** 4 <= 0.1
    assert s[0] >= b[0]
    assert np.allclose(simultaneous_alphas(1, 0.1, "sidak"), 0.1)
    with pytest.raises(ValueError):
        simultaneous_alphas(0, 0.1)
    with pytest.raises(ValueError):
        simultaneous_alphas(2, 0.0)
    with pytest.raises(ValueError):
        simultaneous_alphas(2, 0.1, "holm")


def test_jeffreys_rate():
    assert jeffreys_rate(0, 0) == pytest.approx(0.5)
    assert jeffreys_rate(0, 9) == pytest.approx(0.05)
    assert jeffreys_rate(9, 99) == pytest.approx(0.095)
    arr = jeffreys_rate(np.array([0, 1]), np.array([0, 1]))
    assert np.allclose(arr, [0.5, 0.75])


def test_weighted_mean():
    assert weighted_mean([1.0, 0.0], [3.0, 1.0]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        weighted_mean([1.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        weighted_mean([1.0, 0.0], [1.0])
    assert weighted_mean([0.2, 0.4], [-1.0, 2.0]) == pytest.approx(0.6)


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 1, 1, 0]) == pytest.approx(0.5)
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 1], [0, 0, 0]) == pytest.approx(0.0)
    assert cohen_kappa([1, 1], [1, 1]) is None
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa([1, 0], [1])
    assert math.isclose(cohen_kappa([1, 0, 1, 0], [0, 0, 0, 0]), 0.0, abs_tol=1e-12)
