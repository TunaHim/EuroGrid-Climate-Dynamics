import numpy as np
import pytest

from eurogrid.biasadjust import apply_quantile_map, fit_quantile_map

Q = np.linspace(0.01, 0.99, 99)
rng = np.random.default_rng(0)


def test_identity_when_model_equals_obs():
    x = rng.weibull(2.0, (2000, 3, 4)) * 8
    m = fit_quantile_map(x, x, Q)
    inner = (x >= m.model[0]) & (x <= m.model[-1])
    np.testing.assert_allclose(apply_quantile_map(m, x)[inner], x[inner])


def test_corrects_shift_and_scale():
    obs = rng.normal(8.0, 3.0, (20000, 2))
    model = 0.6 * rng.normal(8.0, 3.0, (20000, 2)) + 2.0  # mean 6.8, sd 1.8
    adj = apply_quantile_map(fit_quantile_map(model, obs, Q), model)
    np.testing.assert_allclose(adj.mean(axis=0), obs.mean(axis=0), atol=0.1)
    np.testing.assert_allclose(adj.std(axis=0), obs.std(axis=0), rtol=0.05)


def test_monotonic_output_for_monotonic_input():
    m = fit_quantile_map(rng.gamma(2, 3, (5000, 1)), rng.weibull(1.8, (5000, 1)) * 9, Q)
    x = np.linspace(-5, 60, 500)[:, None]
    assert np.all(np.diff(apply_quantile_map(m, x)[:, 0]) >= 0)


def test_constant_extrapolation_at_edges():
    model = np.arange(101.0)[:, None]
    obs = 2 * np.arange(101.0)[:, None]
    m = fit_quantile_map(model, obs, np.array([0.1, 0.5, 0.9]))
    out = apply_quantile_map(m, np.array([[-100.0], [0.0], [10.0], [30.0], [90.0], [1000.0]]))[:, 0]
    np.testing.assert_allclose(out, [20, 20, 20, 60, 180, 180])


def test_cells_are_mapped_independently_and_nan_passes_through():
    model = np.stack([np.arange(100.0), np.arange(100.0)], axis=1)
    obs = np.stack([np.arange(100.0) + 5, np.arange(100.0) * 3], axis=1)
    m = fit_quantile_map(model, obs, Q)
    out = apply_quantile_map(m, np.array([[50.0, 50.0], [np.nan, 10.0]]))
    np.testing.assert_allclose(out[0], [55.0, 150.0])
    assert np.isnan(out[1, 0]) and np.isclose(out[1, 1], 30.0)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="cell shapes"):
        fit_quantile_map(np.zeros((10, 2)), np.zeros((10, 3)), Q)
    with pytest.raises(ValueError, match="quantiles"):
        fit_quantile_map(np.zeros((10, 2)), np.zeros((10, 2)), np.array([0.5, 0.2]))
    with pytest.raises(ValueError, match="at least one time step"):
        fit_quantile_map(np.zeros((0, 2)), np.zeros((10, 2)), Q)
    m = fit_quantile_map(np.zeros((10, 2)), np.zeros((10, 2)), Q)
    with pytest.raises(ValueError, match="cell shape"):
        apply_quantile_map(m, np.zeros((10, 3)))


def test_empty_input_and_tied_model_quantiles():
    m = fit_quantile_map(np.full((50, 1), 5.0), np.arange(50.0)[:, None], Q)
    np.testing.assert_allclose(apply_quantile_map(m, np.array([[5.0]])), [[np.mean(m.obs[:, 0])]])
    assert apply_quantile_map(m, np.zeros((0, 1))).shape == (0, 1)


def test_cell_without_calibration_maps_to_nan():
    rng = np.random.default_rng(3)
    model = rng.normal(size=(50, 2))
    model[:, 1] = np.nan
    obs = rng.normal(size=(50, 2))
    m = fit_quantile_map(model, obs, np.linspace(0, 1, 11))
    out = apply_quantile_map(m, np.ones((4, 2)))
    assert np.isfinite(out[:, 0]).all()
    assert np.isnan(out[:, 1]).all()
