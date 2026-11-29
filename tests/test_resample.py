import numpy as np
import pytest
import xarray as xr

from eurogrid.contract import validate_canonical
from eurogrid.resample import coarsen_area_weighted, daily_mean_wind


def grid(ntime=8, lat=None, lon=None, u=None, v=None, freq_h=6):
    lat = np.arange(60.0, 52.0, -0.25) if lat is None else lat
    lon = np.arange(0.0, 8.0, 0.25) if lon is None else lon
    time = np.datetime64("2010-01-01") + np.arange(ntime) * np.timedelta64(freq_h, "h")
    shape = (ntime, lat.size, lon.size)
    u = np.ones(shape) if u is None else np.broadcast_to(u, shape)
    v = np.zeros(shape) if v is None else np.broadcast_to(v, shape)
    ds = xr.Dataset(
        {
            "u100": (("time", "lat", "lon"), u.astype("float64")),
            "v100": (("time", "lat", "lon"), v.astype("float64")),
        },
        coords={"time": time, "lat": lat, "lon": lon},
        attrs={"source": "synthetic"},
    )
    ds["ws100"] = np.hypot(ds.u100, ds.v100)
    for n in ds.data_vars:
        ds[n].attrs["units"] = "m s-1"
    return validate_canonical(ds)


def test_daily_mean_speed_of_mean_components_is_lower():
    # wind reverses within the day: mean speed 5, speed of mean components 0
    u = np.array([5.0, -5.0, 5.0, -5.0, 3.0, 3.0, 3.0, 3.0])[:, None, None]
    ds = grid(u=u)
    out = daily_mean_wind(ds)
    assert out.sizes["time"] == 2
    np.testing.assert_allclose(out.ws100.isel(lat=0, lon=0), [0.0, 3.0])
    assert (out.ws100 <= ds.ws100.resample(time="1D").mean() + 1e-12).all()


def test_daily_mean_skips_days_missing_from_input():
    ds = grid(ntime=8)
    gap = xr.concat([ds, ds.assign_coords(time=ds.time + np.timedelta64(30, "D"))], "time")
    out = daily_mean_wind(gap)
    assert out.sizes["time"] == 4
    assert not out.ws100.isnull().any()


def test_coarsen_constant_field_and_shape():
    ds = grid(u=np.full(1, 4.0), v=np.full(1, 3.0))
    out = coarsen_area_weighted(ds, 4)
    assert out.sizes["lat"] == 8 and out.sizes["lon"] == 8
    np.testing.assert_allclose(out.ws100, 5.0)
    np.testing.assert_allclose(out.lon.values[:2], [0.375, 1.375])
    assert np.all(np.diff(out.lat.values) < 0)


def test_coarsen_is_area_weighted_and_trims_edges():
    lat = np.array([80.0, 60.0, 0.0])  # third row is a partial block and must be dropped
    lon = np.array([0.0, 1.0, 2.0])
    u = np.array([1.0, 0.0, 9.0])[None, :, None]
    ds = grid(ntime=1, lat=lat, lon=lon, u=u)
    out = coarsen_area_weighted(ds, 2)
    w = np.cos(np.deg2rad([80.0, 60.0]))
    assert out.sizes["lat"] == 1 and out.sizes["lon"] == 1
    np.testing.assert_allclose(out.u100.values.ravel(), [w[0] / w.sum()])
    np.testing.assert_allclose(out.lat.values, [(w * [80.0, 60.0]).sum() / w.sum()])


def test_coarsen_ignores_nan_and_rejects_bad_factor():
    u = np.ones((1, 4, 4))
    u[0, 0, 0] = np.nan
    u[0, 2:, 2:] = np.nan
    ds = grid(ntime=1, lat=np.array([3.0, 2.0, 1.0, 0.0]), lon=np.arange(4.0), u=u)
    out = coarsen_area_weighted(ds, 2)
    assert out.u100.values[0, 0, 0] == pytest.approx(1.0)
    assert np.isnan(out.u100.values[0, 1, 1])
    with pytest.raises(ValueError):
        coarsen_area_weighted(ds, 0)
