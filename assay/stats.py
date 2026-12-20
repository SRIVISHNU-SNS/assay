"""Exact confidence bounds and small statistical helpers.

The one-sided limits here are exact for the sampling design Assay uses.
`hypergeom_upper` inverts the hypergeometric tail for a simple random sample
drawn without replacement from a finite stratum; it is the finite-population
analogue of the binomial Clopper-Pearson limit and the bound certificates are
built on. The binomial limits and Jeffreys smoothing are kept as textbook
building blocks. Bounds are conservative by construction: a certificate is
only worth as much as the weakest step in it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import beta as _beta
from scipy.stats import hypergeom as _hypergeom


def cp_upper(x, n, alpha: float):
    """One-sided Clopper-Pearson upper confidence limit for a binomial rate.

    Returns the smallest u with P(Binomial(n, u) <= x) <= alpha. With X drawn
    from Binomial(n, tau), P(tau <= U(X)) >= 1 - alpha for every tau in [0, 1].
    Accepts scalars or arrays; returns a float for scalar input.
    """
    x_a = np.asarray(x, dtype=float)
    n_a = np.asarray(n, dtype=float)
    alpha_a = np.asarray(alpha, dtype=float)
    if x_a.shape != n_a.shape:
        raise ValueError("x and n must have the same shape")
    if alpha_a.ndim > 0 and alpha_a.shape != x_a.shape:
        raise ValueError("alpha must be a scalar or have the same shape as x and n")
    if np.any(~np.isfinite(alpha_a)) or np.any(alpha_a <= 0.0) or np.any(alpha_a >= 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if np.any(n_a <= 0):
        raise ValueError("n must be positive; there is no upper bound from zero observations")
    if np.any(x_a < 0) or np.any(x_a > n_a):
        raise ValueError("x must lie between 0 and n")
    # beta.ppf is inverted at n - x = 0, so nudge that case and overwrite it below.
    b = np.maximum(n_a - x_a, 0.5)
    u = _beta.ppf(1.0 - alpha_a, x_a + 1.0, b)
    u = np.where(x_a >= n_a, 1.0, u)
    return float(u) if np.ndim(u) == 0 else u


def cp_lower(x, n, alpha: float):
    """One-sided Clopper-Pearson lower confidence limit for a binomial rate.

    Returns the largest l with P(Binomial(n, l) >= x) <= alpha. Zero when x = 0.
    """
    x_a = np.asarray(x, dtype=float)
    n_a = np.asarray(n, dtype=float)
    alpha_a = np.asarray(alpha, dtype=float)
    if x_a.shape != n_a.shape:
        raise ValueError("x and n must have the same shape")
    if alpha_a.ndim > 0 and alpha_a.shape != x_a.shape:
        raise ValueError("alpha must be a scalar or have the same shape as x and n")
    if np.any(~np.isfinite(alpha_a)) or np.any(alpha_a <= 0.0) or np.any(alpha_a >= 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if np.any(n_a <= 0):
        raise ValueError("n must be positive")
    if np.any(x_a < 0) or np.any(x_a > n_a):
        raise ValueError("x must lie between 0 and n")
    a = np.maximum(x_a, 0.5)
    lo = _beta.ppf(alpha_a, a, n_a - x_a + 1.0)
    lo = np.where(x_a <= 0, 0.0, lo)
    return float(lo) if np.ndim(lo) == 0 else lo


def hypergeom_upper(x, n, W, alpha):
    """Exact one-sided upper limit for a wrong share under sampling without replacement.

    A stratum holds W accepted traces, D of them wrong. An audit draws n of
    them uniformly without replacement and finds x wrong. The returned limit
    is d_max / W, where d_max is the largest D for which
    P(Hypergeometric(W, D, n) <= x) > alpha. Equivalently, the true wrong
    share D / W is at most the limit with probability at least 1 - alpha for
    every D in 0..W.

    This is the finite-population analogue of `cp_upper`. It reduces to the
    observed share x / W when the whole stratum is audited, and is valid even
    when the wrong rate is close to 1 and the sample is small, where the
    binomial limit can sit a hair below the truth. Accepts scalars or arrays;
    returns a float for scalar input.
    """
    x_a = np.asarray(x, dtype=float)
    n_a = np.asarray(n, dtype=float)
    W_a = np.asarray(W, dtype=float)
    alpha_a = np.asarray(alpha, dtype=float)
    x_b, n_b, W_b, alpha_b = np.broadcast_arrays(x_a, n_a, W_a, alpha_a)
    shape = x_b.shape
    scalar = shape == ()
    x_f = np.atleast_1d(x_b).astype(float).ravel()
    n_f = np.atleast_1d(n_b).astype(float).ravel()
    W_f = np.atleast_1d(W_b).astype(float).ravel()
    alpha_f = np.atleast_1d(alpha_b).astype(float).ravel()

    if (
        np.any(~np.isfinite(x_f))
        or np.any(~np.isfinite(n_f))
        or np.any(~np.isfinite(W_f))
        or np.any(~np.isfinite(alpha_f))
    ):
        raise ValueError("x, n, W, and alpha must be finite")
    if np.any(alpha_f <= 0.0) or np.any(alpha_f >= 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if np.any(W_f < 1.0) or np.any(W_f != np.rint(W_f)):
        raise ValueError("W must be a positive integer (the stratum size)")
    if np.any(n_f < 1.0) or np.any(n_f > W_f) or np.any(n_f != np.rint(n_f)):
        raise ValueError("n must be a whole number of observations with 1 <= n <= W")
    if np.any(x_f < 0.0) or np.any(x_f > n_f) or np.any(x_f != np.rint(x_f)):
        raise ValueError("x must be a whole number with 0 <= x <= n")

    x_i = x_f.astype(np.int64)
    n_i = n_f.astype(np.int64)
    W_i = W_f.astype(np.int64)
    out = np.ones(x_i.shape, dtype=float)
    todo = x_i < n_i
    if np.any(todo):
        xt = x_i[todo]
        nt = n_i[todo]
        Wt = W_i[todo]
        at = alpha_f[todo]
        # P(X <= x | D) decreases in D: true at D = 0, false at D = W when x < n.
        lo = np.zeros(xt.shape, dtype=np.int64)
        hi = Wt.copy()
        while np.any(hi - lo > 1):
            mid = (lo + hi) // 2
            keep = _hypergeom.cdf(xt, Wt, mid, nt) > at
            lo = np.where(keep, mid, lo)
            hi = np.where(keep, hi, mid)
        out[todo] = lo / Wt
    out = out.reshape(shape)
    return float(out) if scalar else out


def simultaneous_alphas(m: int, delta: float, method: str = "bonferroni") -> np.ndarray:
    """Per-stratum error levels whose union is at most delta.

    bonferroni: delta / m. Valid with no assumptions.
    sidak: 1 - (1 - delta)^(1/m). Slightly sharper and valid when the
    stratum samples are independent, which is how designs are drawn here.
    """
    if m < 1:
        raise ValueError("need at least one stratum")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    if method == "bonferroni":
        return np.full(m, delta / m, dtype=float)
    if method == "sidak":
        return np.full(m, 1.0 - (1.0 - delta) ** (1.0 / m), dtype=float)
    raise ValueError(f"unknown simultaneous method {method!r}; use bonferroni or sidak")


def jeffreys_rate(x, n):
    """Smoothed wrong-rate estimate (x + 1/2) / (n + 1).

    Keeps a stratum estimate away from zero when a small audit happens to
    see no errors. With n = 0 this returns 0.5; callers that need to treat
    unaudited strata differently do so explicitly.
    """
    return (np.asarray(x, dtype=float) + 0.5) / (np.asarray(n, dtype=float) + 1.0)


def weighted_mean(values, weights) -> float:
    """Weighted average with a clear error when the weights sum to zero."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.shape != w.shape:
        raise ValueError("values and weights must have the same shape")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights must sum to a positive number")
    return float((v * w).sum() / total)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Cohen's kappa for two binary label lists. None when undefined."""
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    n = len(a)
    if n == 0:
        return None
    po = sum(int(x == y) for x, y in zip(a, b)) / n
    pa = sum(int(x == 1) for x in a) / n
    pb = sum(int(y == 1) for y in b) / n
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if math.isclose(pe, 1.0):
        return None
    return (po - pe) / (1.0 - pe)
