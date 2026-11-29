from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from eurogrid.contract import validate_canonical
from eurogrid.data.cmip6 import decode_cf_time, load_cmip6_wind

BOX = dict(lat_min=40, lat_max=60, lon_min=-20, lon_max=20)


def fake_store(var: str, calendar: str = "proleptic_gregorian", ndays: int = 10, masked: bool = False):
    """Pangeo-like layout: lat ascending, lon 0..350, plev in Pa, raw CF time numbers at 12 UTC."""
    lat = np.arange(-80, 81, 10.0)
    lon = np.arange(0, 360, 10.0)
    plev = np.array([100000.0, 85000.0, 50000.0])
    time = np.arange(ndays) + 0.5 + 365 * 10  # days since 2000-01-01 12:00 in this calendar, roughly
    shape = (ndays, plev.size, lat.size, lon.size)
    if var == "ua":  # value = wrapped longitude, so the roll can be checked
        data = np.broadcast_to(((lon + 180) % 360 - 180)[None, None, None, :], shape).astype("float32")
    else:  # value = day index, so time selection can be checked
        data = np.broadcast_to(np.arange(ndays, dtype="float32")[:, None, None, None], shape)
    data = data.copy()
    data[:, 1:] = 99.0  # other levels must never be returned
    if masked:
        data[:, 0, lat == 50, :] = np.nan
    ds = xr.Dataset(
        {var: (("time", "plev", "lat", "lon"), data, {"units": "m s-1"})},
        coords={
            "time": ("time", time, {"units": "days since 2000-01-01 12:00:00", "calendar": calendar}),
            "plev": ("plev", plev, {"units": "Pa"}),
            "lat": lat,
            "lon": lon,
        },
    )
    return ds


def opener(**kw):
    return lambda path: fake_store("ua" if "/ua/" in path else "va", **kw)


TEMPLATE = "gs://fake/{var}/gr/"


@pytest.mark.parametrize("calendar", ["proleptic_gregorian", "noleap", "360_day"])
def test_loader_contract_level_roll_crop(tmp_path, calendar):
    t, keep = decode_cf_time(
        fake_store("ua", calendar).time.values, "days since 2000-01-01 12:00:00", calendar
    )
    start = t[keep][2].astype("datetime64[s]").item()
    end = t[keep][6].astype("datetime64[s]").item()
    ds = load_cmip6_wind(
        start, end, **BOX, cache_dir=tmp_path, store_template=TEMPLATE, open_store=opener(calendar=calendar)
    )
    validate_canonical(ds)
    assert ds.attrs["source"] == "cmip6" and ds.attrs["calendar"] == calendar
    assert np.all(np.diff(ds.lat.values) < 0) and np.all(np.diff(ds.lon.values) > 0)
    assert ds.lon.values.min() >= -20 and ds.lon.values.max() <= 20
    assert ds.sizes["time"] == 4
    np.testing.assert_array_equal(ds.u100.isel(time=0, lat=0).values, ds.lon.values)
    np.testing.assert_array_equal(ds.v100.isel(lat=0, lon=0).values, [2, 3, 4, 5])
    assert (ds.time.dt.hour == 0).all()
    assert not (ds.u100 == 99).any()
    np.testing.assert_allclose(ds.ws100, np.hypot(ds.u100, ds.v100))


def test_masked_cells_stay_nan_and_cache_is_reused(tmp_path):
    s, e = datetime(2009, 12, 27), datetime(2010, 1, 1)
    kw = dict(cache_dir=tmp_path, store_template=TEMPLATE)
    ds = load_cmip6_wind(s, e, **BOX, **kw, open_store=opener(masked=True))
    assert ds.u100.sel(lat=50).isnull().all() and ds.u100.sel(lat=40).notnull().all()
    assert ds.ws100.sel(lat=50).isnull().all()
    assert not list(tmp_path.glob("*.tmp"))

    def boom(path):
        raise AssertionError("store opened despite cache")

    again = load_cmip6_wind(s, e, **BOX, **kw, open_store=boom)
    xr.testing.assert_identical(ds.load(), again.load())


def test_missing_level_and_wrong_units_and_empty_window(tmp_path):
    kw = dict(cache_dir=tmp_path, store_template=TEMPLATE, open_store=opener())
    s, e = datetime(2009, 12, 27), datetime(2010, 1, 1)
    with pytest.raises(ValueError, match="Pa not in plev"):
        load_cmip6_wind(s, e, **BOX, **kw, level_pa=92500.0)
    with pytest.raises(ValueError, match="no CMIP6 days"):
        load_cmip6_wind(datetime(1990, 1, 1), datetime(1990, 2, 1), **BOX, **kw)

    def bad_units(path):
        ds = fake_store("ua" if "/ua/" in path else "va")
        ds[list(ds.data_vars)[0]].attrs["units"] = "km h-1"
        return ds

    with pytest.raises(ValueError, match="units"):
        load_cmip6_wind(s, e, **BOX, cache_dir=tmp_path, store_template=TEMPLATE, open_store=bad_units)


def test_decode_standard_with_hour_offset():
    t, keep = decode_cf_time(np.array([0.0, 0.5, 59.5, 60.0]), "days since 2000-01-01 12:00:00", "standard")
    assert keep.all()
    assert t.astype("datetime64[D]").astype(str).tolist() == [
        "2000-01-01",
        "2000-01-02",  # 12:00 + 0.5 d crosses midnight
        "2000-03-01",
        "2000-03-01",
    ]
    t, _ = decode_cf_time(np.array([12.0, 11.0]), "hours since 2000-01-01 12:00", "standard")
    assert t.astype("datetime64[D]").astype(str).tolist() == ["2000-01-02", "2000-01-01"]


def test_decode_noleap_skips_feb29():
    t, keep = decode_cf_time(np.array([58.0, 59.0, 365.0]), "days since 2000-01-01", "noleap")
    assert keep.all()
    assert t.astype("datetime64[D]").astype(str).tolist() == ["2000-02-28", "2000-03-01", "2001-01-01"]


def test_decode_360day_drops_nonexistent_dates():
    days = np.array([57.0, 58.0, 59.0, 60.0, 29.0])  # Feb 28, 29, 30, Mar 1, Jan 30
    t, keep = decode_cf_time(days, "days since 2001-01-01", "360_day")
    assert keep.tolist() == [True, False, False, True, True]
    assert np.isnat(t[~keep]).all()
    assert t[keep].astype("datetime64[D]").astype(str).tolist() == ["2001-02-28", "2001-03-01", "2001-01-30"]


def test_decode_hours_units_and_rejects_unknown():
    t, _ = decode_cf_time(np.array([36.0]), "hours since 1850-01-01 00:00:00", "gregorian")
    assert str(t[0].astype("datetime64[D]")) == "1850-01-02"
    with pytest.raises(ValueError, match="calendar"):
        decode_cf_time(np.array([0.0]), "days since 2000-01-01", "julian")
    with pytest.raises(ValueError, match="units"):
        decode_cf_time(np.array([0.0]), "months since 2000-01-01", "standard")


def test_cache_rejects_other_store_and_partial_days(tmp_path):
    s, e = datetime(2009, 12, 27), datetime(2010, 1, 1)
    load_cmip6_wind(s, e, **BOX, cache_dir=tmp_path, store_template=TEMPLATE, open_store=opener())
    with pytest.raises(ValueError, match="use another label"):
        load_cmip6_wind(s, e, **BOX, cache_dir=tmp_path, store_template=TEMPLATE.replace("fake", "other"))
    with pytest.raises(ValueError, match="whole days"):
        load_cmip6_wind(datetime(2009, 12, 27, 12), e, **BOX, cache_dir=tmp_path, store_template=TEMPLATE)
