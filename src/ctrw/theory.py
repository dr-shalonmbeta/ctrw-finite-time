"""Closed-form results used as independent checks on the simulation."""
import numpy as np
from scipy.special import gamma


def mean_waiting_time(alpha, t0=1.0, cutoff=np.inf):
    """Mean of the (truncated) Pareto density; infinite if alpha <= 1 and there is no cutoff."""
    if np.isinf(cutoff):
        return alpha * t0 / (alpha - 1) if alpha > 1 else np.inf
    norm = alpha * t0**alpha / (1 - (t0 / cutoff) ** alpha)
    if np.isclose(alpha, 1.0):
        return norm * np.log(cutoff / t0)
    return norm * (cutoff ** (1 - alpha) - t0 ** (1 - alpha)) / (1 - alpha)


def msd_subdiffusive(t, alpha, t0=1.0):
    """Leading long-time MSD for 0 < alpha < 1 without a cutoff.

    From psi(s) ~ 1 - Gamma(1-alpha) (t0 s)^alpha the mean number of steps is
    (t/t0)^alpha / (Gamma(1-alpha) Gamma(1+alpha)), and unit steps give MSD = <n>.
    """
    if not 0 < alpha < 1:
        raise ValueError("requires 0 < alpha < 1")
    return (np.asarray(t) / t0) ** alpha / (gamma(1 - alpha) * gamma(1 + alpha))


def msd_normal(t, mean_wait):
    """Long-time MSD when the mean waiting time is finite."""
    return np.asarray(t) / mean_wait
