"""Cluster resampling used for the reported intervals and tests.

The numerical procedures (draw order, chunking, percentiles, sign flips, p-value formula) are those of the
evaluation. Input validation was added for the release. It runs before any draw and raises ValueError or
TypeError. Integer input is converted to float64 before any arithmetic, so that unsigned or narrow types cannot wrap.
Floating-point input is passed on unchanged and gives the same numbers as before. See CHANGES.md.
"""
import numbers

import numpy as np

N_HORIZONS = 5
MIN_DRAWS = 100


def _draws(name, n):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(n).__name__}")
    if n < MIN_DRAWS:
        raise ValueError(f"{name} must be at least {MIN_DRAWS}, got {n}")


def _finite(name, x, ndim):
    x = np.asarray(x)
    if x.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real numeric array, got dtype {x.dtype}")
    if x.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s), got shape {x.shape}")
    if x.size == 0:
        raise ValueError(f"{name} is empty")
    if x.dtype.kind in "iu":
        return x.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains {int((~np.isfinite(x)).sum())} non-finite value(s)")
    return x


def _groups(name, ids, n):
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iuUS":
        raise TypeError(f"{name} must hold integer or string identifiers, got dtype {ids.dtype}")
    if ids.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {ids.shape}")
    if ids.dtype.kind in "US" and (np.char.str_len(ids) == 0).any():
        raise ValueError(f"{name} contains empty identifiers")
    if len(np.unique(ids)) < 2:
        raise ValueError(f"{name} must contain at least two groups")
    return ids


def _squared_errors(name, x, n=None):
    x = _finite(name, x, 2)
    if x.shape[1] != N_HORIZONS:
        raise ValueError(f"{name} must have {N_HORIZONS} horizon columns, got shape {x.shape}")
    if n is not None and x.shape[0] != n:
        raise ValueError(f"{name} must have {n} rows, got {x.shape[0]}")
    if (x < 0).any():
        raise ValueError(f"{name} contains negative squared errors")
    return x


def _counts(name, c):
    c = _finite(name, c, 1)
    if (c <= 0).any():
        raise ValueError(f"{name} must be positive")
    if (c != np.floor(c)).any():
        raise ValueError(f"{name} must hold whole numbers")
    if len(c) < 2:
        raise ValueError(f"{name} must contain at least two groups")
    return c


def scene_block_stats(arr_a, arr_b, sids, n_boot=10000, n_perm=100000, seed=20261221):
    """Mean of a, mean difference a - b, scene-bootstrap intervals and a two-sided sign-flip p-value."""
    arr_a = _finite("arr_a", arr_a, 1)
    arr_b = _finite("arr_b", arr_b, 1)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"arr_a and arr_b must have equal length, got {len(arr_a)} and {len(arr_b)}")
    sids = _groups("sids", sids, len(arr_a))
    _draws("n_boot", n_boot)
    _draws("n_perm", n_perm)
    # evaluated procedure
    rng = np.random.RandomState(seed)
    uniq, inv = np.unique(sids, return_inverse=True)
    S = len(uniq)
    diff = arr_a - arr_b
    sum_d = np.bincount(inv, weights=diff, minlength=S)
    sum_a = np.bincount(inv, weights=arr_a, minlength=S)
    cnt = np.bincount(inv, minlength=S).astype(np.float64)
    obs_a = float(sum_a.sum() / cnt.sum())
    obs_diff = float(sum_d.sum() / cnt.sum())
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_d = np.empty(n_boot, dtype=np.float64)
    for i in range(0, n_boot, 1000):
        m = min(1000, n_boot - i)
        idx = rng.randint(0, S, size=(m, S))
        c_s = cnt[idx].sum(axis=1)
        boot_a[i:i+m] = sum_a[idx].sum(axis=1) / c_s
        boot_d[i:i+m] = sum_d[idx].sum(axis=1) / c_s
    ge = 0
    abs_obs = abs(sum_d.sum())
    for i in range(0, n_perm, 5000):
        m = min(5000, n_perm - i)
        signs = rng.choice([-1.0, 1.0], size=(m, S))
        vals = np.abs(signs @ sum_d)
        ge += int((vals >= abs_obs - 1e-12).sum())
    return {
        "mean_a": obs_a,
        "ci95_a": [float(np.percentile(boot_a, 2.5)), float(np.percentile(boot_a, 97.5))],
        "delta_a_minus_b": obs_diff,
        "ci95_delta": [float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))],
        "p_scene_block_perm": float((ge + 1.0) / (n_perm + 1.0)),
        "n_scenes": int(S),
        "n_windows": int(len(arr_a)),
    }


def scene_ci_only(arr, sids, n_boot=10000, seed=20261221):
    """Window mean with a scene-bootstrap interval."""
    arr = _finite("arr", arr, 1)
    sids = _groups("sids", sids, len(arr))
    _draws("n_boot", n_boot)
    # evaluated procedure
    rng = np.random.RandomState(seed)
    uniq, inv = np.unique(sids, return_inverse=True)
    S = len(uniq)
    sum_a = np.bincount(inv, weights=arr, minlength=S)
    cnt = np.bincount(inv, minlength=S).astype(np.float64)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(0, n_boot, 1000):
        m = min(1000, n_boot - i)
        idx = rng.randint(0, S, size=(m, S))
        boot[i:i+m] = sum_a[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return {"mean": float(arr.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n_scenes": int(S)}


def vehicle_cluster_ci(veh_se, veh_cnt, n_boot=2000, seed=20261221):
    """Vehicle-bootstrap intervals of the pooled RMSE at 1 to 5 s from per-vehicle sums of squared errors."""
    veh_cnt = _counts("veh_cnt", veh_cnt)
    veh_se = _squared_errors("veh_se", veh_se, len(veh_cnt))
    _draws("n_boot", n_boot)
    # evaluated procedure
    rng = np.random.RandomState(seed)
    G = len(veh_cnt)
    boots = np.empty((n_boot, 5), dtype=np.float64)
    for i in range(0, n_boot, 250):
        m = min(250, n_boot - i)
        idx = rng.randint(0, G, size=(m, G))
        boots[i:i+m] = np.sqrt(veh_se[idx].sum(axis=1) / veh_cnt[idx].sum(axis=1, keepdims=True))
    return {f"{h+1}s": [round(float(np.percentile(boots[:, h], 2.5)), 4), round(float(np.percentile(boots[:, h], 97.5)), 4)] for h in range(5)}


def vehicle_paired_perm(veh_se_a, veh_se_b, veh_cnt, n_perm=20000, seed=20261221):
    """RMSE differences a - b at 1 to 5 s with two-sided vehicle sign-flip p-values."""
    veh_cnt = _counts("veh_cnt", veh_cnt)
    veh_se_a = _squared_errors("veh_se_a", veh_se_a, len(veh_cnt))
    veh_se_b = _squared_errors("veh_se_b", veh_se_b, len(veh_cnt))
    _draws("n_perm", n_perm)
    # evaluated procedure
    rng = np.random.RandomState(seed)
    G = len(veh_cnt)
    diff = veh_se_a - veh_se_b
    obs = np.abs(diff.sum(axis=0))
    ge = np.zeros(5, dtype=np.int64)
    for i in range(0, n_perm, 2000):
        m = min(2000, n_perm - i)
        signs = rng.choice([-1.0, 1.0], size=(m, G))
        ge += (np.abs(signs @ diff) >= obs[None, :] - 1e-12).sum(axis=0)
    ra = np.sqrt(veh_se_a.sum(axis=0) / veh_cnt.sum())
    rb = np.sqrt(veh_se_b.sum(axis=0) / veh_cnt.sum())
    return {f"{h+1}s": {"delta_rmse": round(float(ra[h] - rb[h]), 4), "p_veh_block_perm": float((ge[h] + 1.0) / (n_perm + 1.0))} for h in range(5)}
