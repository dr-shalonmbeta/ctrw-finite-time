import numpy as np
import pytest

import ctrw


def test_waiting_times_respect_bounds_and_mean():
    w = ctrw.sample_waiting_times(400_000, 0.6, cutoff=100.0, seed=1)
    assert w.min() >= 1 and w.max() <= 100
    assert w.mean() == pytest.approx(ctrw.mean_waiting_time(0.6, cutoff=100.0), rel=0.01)


def test_mean_waiting_time_is_continuous_at_alpha_one():
    a = ctrw.mean_waiting_time(1.0, cutoff=50.0)
    assert ctrw.mean_waiting_time(1 + 1e-6, cutoff=50.0) == pytest.approx(a, rel=1e-4)
    assert np.isinf(ctrw.mean_waiting_time(0.7))


def test_no_motion_before_minimum_wait():
    assert not ctrw.simulate(100, [0.5, 0.99], 0.6).any()


def test_reproducible():
    t = [10.0, 100.0]
    np.testing.assert_array_equal(ctrw.simulate(50, t, 0.6, seed=3), ctrw.simulate(50, t, 0.6, seed=3))


def test_uncapped_walk_matches_subdiffusive_law():
    t = np.geomspace(1e4, 1e6, 9)
    m = ctrw.msd(ctrw.simulate(40_000, t, 0.6, seed=2))
    np.testing.assert_allclose(m, ctrw.msd_subdiffusive(t, 0.6), rtol=0.05)


def test_truncated_walk_becomes_diffusive():
    t = np.geomspace(1e4, 1e5, 7)
    m = ctrw.msd(ctrw.simulate(20_000, t, 0.6, cutoff=100.0, seed=2))
    np.testing.assert_allclose(m, ctrw.msd_normal(t, ctrw.mean_waiting_time(0.6, cutoff=100.0)), rtol=0.05)


def test_local_exponent_recovers_power_law():
    t = np.geomspace(1, 100, 20)
    np.testing.assert_allclose(ctrw.local_exponent(t, 3 * t**0.7)[1], 0.7)


def test_bootstrap_interval_contains_estimate():
    t = np.geomspace(10, 1000, 10)
    _, est, lo, hi = ctrw.bootstrap_exponent(t, ctrw.simulate(3000, t, 0.7, seed=4), n_boot=100)
    assert np.all((lo <= est) & (est <= hi))


@pytest.mark.parametrize("kw", [dict(alpha=-1), dict(alpha=0.5, t0=0), dict(alpha=0.5, cutoff=0.5)])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        ctrw.simulate(5, [1.0, 2.0], **kw)
