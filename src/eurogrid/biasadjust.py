"""Empirical quantile mapping (pure functions, no I/O).

``fit_quantile_map`` estimates the model and observed quantiles at the same
probability levels along the time axis (axis 0), separately for every other
index (e.g. every grid cell). ``apply_quantile_map`` maps a model value to the
observed value at the same quantile, with linear interpolation between the
fitted quantiles and constant extrapolation beyond them (a value above the
highest fitted model quantile gets the highest fitted observed quantile).

Fitting and applying are separate so a map fitted on one sample (calibration
winters) can be evaluated on another (validation winters). The map corrects
the marginal distribution only: it cannot change the timing, ordering or
persistence of model weather, because it is monotonic in each cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantileMap:
    """Fitted quantiles: ``model`` and ``obs`` have shape ``(len(quantiles), *cell_shape)``."""

    quantiles: np.ndarray
    model: np.ndarray
    obs: np.ndarray


def fit_quantile_map(model: np.ndarray, obs: np.ndarray, quantiles: np.ndarray) -> QuantileMap:
    """Fit an empirical quantile map from ``model`` to ``obs`` along axis 0.

    ``model`` and ``obs`` may have different lengths along axis 0 but must
    share the remaining (cell) shape. NaNs are ignored. ``quantiles`` are
    probability levels in [0, 1], strictly increasing.
    """
    model, obs, q = np.asarray(model, float), np.asarray(obs, float), np.asarray(quantiles, float)
    if model.shape[1:] != obs.shape[1:]:
        raise ValueError(f"cell shapes differ: model {model.shape[1:]} vs obs {obs.shape[1:]}")
    if q.ndim != 1 or q.size < 2 or np.any(np.diff(q) <= 0) or q[0] < 0 or q[-1] > 1:
        raise ValueError("quantiles must be a strictly increasing 1-D array in [0, 1] with >= 2 values")
    if model.shape[0] == 0 or obs.shape[0] == 0:
        raise ValueError("model and obs need at least one time step to fit")
    return QuantileMap(q, np.nanquantile(model, q, axis=0), np.nanquantile(obs, q, axis=0))


def apply_quantile_map(mapping: QuantileMap, model: np.ndarray) -> np.ndarray:
    """Apply ``mapping`` to ``model`` (time on axis 0, same cell shape as the fit).

    Linear interpolation between fitted quantiles; constant beyond the fitted
    range. Monotonic non-decreasing in each cell. NaN in gives NaN out.
    Tied model quantiles (e.g. a constant cell) map to the mean of their
    observed quantiles, not to the last one.
    """
    model = np.asarray(model, float)
    cells = mapping.model.shape[1:]
    if model.shape[1:] != cells:
        raise ValueError(f"cell shape {model.shape[1:]} does not match the fitted map {cells}")
    n_cells = int(np.prod(cells))
    x = model.reshape(model.shape[0], n_cells)
    mq = mapping.model.reshape(mapping.quantiles.size, n_cells)
    oq = mapping.obs.reshape(mapping.quantiles.size, n_cells)
    out = np.empty_like(x)
    for j in range(n_cells):
        if not (np.isfinite(mq[:, j]).all() and np.isfinite(oq[:, j]).all()):
            out[:, j] = np.nan  # no calibration data for this cell
            continue
        knots, inv = np.unique(mq[:, j], return_inverse=True)
        values = np.bincount(inv, weights=oq[:, j]) / np.bincount(inv)
        out[:, j] = np.interp(x[:, j], knots, values)
    out[np.isnan(x)] = np.nan
    return out.reshape(model.shape)
