"""Simulation of unbiased, unit-step continuous-time random walks in one dimension."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _wait(u, alpha, t0, cutoff_mass):
    # Inverse CDF of psi(t) ~ t^(-1-alpha) on [t0, cutoff]. cutoff_mass = 1 - (t0/cutoff)^alpha.
    return t0 * (1.0 - u * cutoff_mass) ** (-1.0 / alpha)


def _check(alpha, t0, cutoff):
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if t0 <= 0:
        raise ValueError("t0 must be positive")
    if cutoff <= t0:
        raise ValueError("cutoff must exceed t0")
    return 1.0 if np.isinf(cutoff) else 1.0 - (t0 / cutoff) ** alpha


def sample_waiting_times(n, alpha, t0=1.0, cutoff=np.inf, seed=0):
    """Draw n waiting times from the (truncated) Pareto density."""
    mass = _check(alpha, t0, cutoff)
    u = np.random.default_rng(seed).random(n)
    return t0 * (1.0 - u * mass) ** (-1.0 / alpha)


@njit(parallel=True, cache=True)
def _simulate(times, seeds, alpha, t0, mass):
    n, m = len(seeds), len(times)
    out = np.empty((n, m), dtype=np.int64)
    for i in prange(n):
        np.random.seed(seeds[i])  # one stream per walker: independent of thread count
        x, k = 0, 0
        t = _wait(np.random.random(), alpha, t0, mass)
        while k < m:
            if t > times[k]:
                out[i, k] = x
                k += 1
            else:
                x += 1 if np.random.random() < 0.5 else -1
                t += _wait(np.random.random(), alpha, t0, mass)
    return out


def simulate(n_walkers, times, alpha, t0=1.0, cutoff=np.inf, seed=0):
    """Return integer positions, shape (n_walkers, len(times)).

    ``times`` must be increasing. Results are reproducible for a given seed and
    do not depend on the number of threads.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be a non-empty increasing 1-D array")
    mass = _check(alpha, t0, cutoff)
    seeds = np.random.SeedSequence(seed).generate_state(n_walkers).astype(np.int64)
    return _simulate(times, seeds, float(alpha), float(t0), mass)
