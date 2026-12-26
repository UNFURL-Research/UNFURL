"""Closed-form quantities of the paper. These helpers were written for the release and are not part of the evaluated model.

All functions check their domain and raise ValueError or TypeError outside it.
"""
import math
import numbers

import numpy as np
from scipy.stats import chi2

CONTRASTS = np.array([[-1, 2, 0, -2, 1], [1, -4, 6, -4, 1]], float) / np.sqrt([[10.0], [70.0]])


def _count(name, n):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"{name} must be positive, got {n}")
    return int(n)


def _real(name, x, low=None, strict=False, high=None):
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    if low is not None and (x < low or (strict and x == low)):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {low}, got {x}")
    if high is not None and x > high:
        raise ValueError(f"{name} must be at most {high}, got {x}")
    return x


def opening_probability(sigma, tau, n_agents):
    """Probability that the unclipped main statistic exceeds tau for quadratic motion and noise of std sigma.

    Without noise the statistic of quadratic motion is exactly zero, so the probability is zero for sigma = 0.
    """
    sigma, tau, n = _real("sigma", sigma, 0), _real("tau", tau, 0), _count("n_agents", n_agents)
    if sigma == 0:
        return 0.0
    ratio = math.sqrt(4 * n * tau) / sigma
    return float(chi2.sf(ratio * ratio if ratio < 1e150 else math.inf, 4 * n))


def rollout_weights(k, dt):
    """Weights of jerks 1..k in position k of the trapezoidal rollout."""
    k, dt = _count("k", k), _real("dt", dt, 0, strict=True)
    n = np.arange(k - 1, -1, -1)
    return dt ** 3 * (0.25 + n * (n + 1) / 2)


def lateral_fit(z, gamma, lam_offset, lam_velocity, t=(-2.0, -1.5, -1.0, -0.5, 0.0)):
    """Linear weights of the penalized lateral fit at the newest sample, with variance factor and arc bias per kappa v^2.

    t holds at least two increasing sample times that end at 0. The arc touches the frame at their mean.
    """
    z, gamma = _real("z", z, 0), _real("gamma", gamma, 0, high=1)
    lam_offset, lam_velocity = _real("lam_offset", lam_offset, 0), _real("lam_velocity", lam_velocity, 0)
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any() or t[-1] != 0:
        raise ValueError("t must hold at least two finite, strictly increasing times that end at 0")
    phi = np.stack([np.ones_like(t), t], 1)
    pen = np.diag([lam_offset * gamma * z + 1e-4, lam_velocity * (0.25 + 0.75 * gamma) * z + 1e-3])
    w = np.linalg.solve(phi.T @ phi + pen, phi.T)[0]
    mid = t.mean()
    return w, float(w @ w), float(w @ (0.5 * (t - mid) ** 2) - 0.5 * (t[-1] - mid) ** 2)


def lateral_acceleration_limit(sigma, span):
    """Lateral acceleration below which the unpenalized fit beats the raw newest position."""
    return 16 * math.sqrt(0.4) * _real("sigma", sigma, 0) / _real("span", span, 0, strict=True) ** 2


def solve(field, start, steps, method="heun"):
    """Explicit Euler or Heun iteration for field(y, tau) from tau = 0 to 1."""
    if method not in ("euler", "heun"):
        raise ValueError(f"method must be 'euler' or 'heun', got {method!r}")
    steps = _count("steps", steps)
    y, h = np.array(start, float), 1.0 / steps
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("start must be non-empty and finite")

    def evaluate(state, tau):
        v = np.asarray(field(state, tau), float)
        if v.shape != y.shape:
            raise ValueError(f"field returned shape {v.shape}, expected {y.shape}")
        if not np.isfinite(v).all():
            raise ValueError(f"field returned non-finite values at tau = {tau}")
        return v

    for s in range(steps):
        v1 = evaluate(y, s * h)
        y = y + h * v1 if method == "euler" else y + 0.5 * h * (v1 + evaluate(y + h * v1, (s + 1) * h))
    return y
