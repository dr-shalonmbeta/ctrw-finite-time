"""Estimators for the mean-square displacement and its local growth exponent."""
import numpy as np


def msd(positions):
    """Ensemble mean-square displacement at each observation time."""
    return np.mean(np.asarray(positions, dtype=float) ** 2, axis=0)


def local_exponent(times, values, window=5):
    """Least-squares slope of log(values) against log(times) in sliding windows.

    Returns (geometric centre of each window, slope).
    """
    lt, lv = np.log(times), np.log(values)
    if window < 2 or window > lt.size:
        raise ValueError("window must be between 2 and the number of times")
    x = np.lib.stride_tricks.sliding_window_view(lt, window)
    y = np.lib.stride_tricks.sliding_window_view(lv, window)
    xc = x - x.mean(axis=1, keepdims=True)
    return np.exp(x.mean(axis=1)), (xc * y).sum(axis=1) / (xc**2).sum(axis=1)


def bootstrap_exponent(times, positions, window=5, n_boot=300, level=0.95, seed=0):
    """Percentile interval for the local exponent, resampling whole trajectories.

    Points on one trajectory are correlated, so individual points must not be resampled.
    Returns (centres, estimate, lower, upper).
    """
    sq = np.asarray(positions, dtype=float) ** 2
    rng = np.random.default_rng(seed)
    centres, estimate = local_exponent(times, sq.mean(axis=0), window)
    n = sq.shape[0]
    boot = np.empty((n_boot, estimate.size))
    for b in range(n_boot):
        weights = np.bincount(rng.integers(0, n, n), minlength=n) / n
        boot[b] = local_exponent(times, weights @ sq, window)[1]
    tail = (1 - level) / 2
    lo, hi = np.quantile(boot, [tail, 1 - tail], axis=0)
    return centres, estimate, lo, hi
