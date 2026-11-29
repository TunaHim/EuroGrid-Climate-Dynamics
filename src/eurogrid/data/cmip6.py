"""CMIP6 loader: daily-mean ``ua``/``va`` at one level from the Pangeo cloud catalogue -> canonical dataset.

Store facts verified 2026-11-29 for EC-Earth3 ``historical`` ``r1i1p1f1`` ``day``
(``gs://cmip6/CMIP6/CMIP/EC-Earth-Consortium/EC-Earth3/historical/r1i1p1f1/day/{ua,va}/gr/v20200310/``):

* Zarr v2, consolidated, anonymous GCS. ``ua``/``va`` are ``(time, plev, lat, lon)``,
  float32, fill value 1e20; chunks span the globe and all 8 levels, so spatial
  cropping reduces the local cache, not the transfer.
* ``plev`` (Pa) includes 100000. ``cell_methods = "time: mean"``: each step is a
  daily mean of the wind *components*, stamped at 12 UTC.
* Grid ``gr``: T255 reduced Gaussian regridded to 512 x 256 (0.703125 deg in
  longitude, ~0.7 deg in latitude), lat ascending, lon 0 -> 359.3.
* Calendar ``proleptic_gregorian``. Other CMIP6 models use ``noleap``/``365_day``
  or ``360_day``; :func:`decode_cf_time` handles these without ``cftime``.

Output follows :mod:`eurogrid.contract`: ``u100``, ``v100``, ``ws100`` on
``(time, lat, lon)``, ``attrs["source"] = "cmip6"``. ``time`` is the start of
each day (00 UTC) of the daily mean. Masked (below-ground) values stay NaN; they
are not filled. ``ws100`` is the speed of the daily-mean components, which is
lower than the daily mean of sub-daily speeds.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np
import xarray as xr

from eurogrid.contract import roll_longitude, subset_domain, validate_canonical

log = logging.getLogger(__name__)

STORE_TEMPLATE: Final = (
    "gs://cmip6/CMIP6/CMIP/EC-Earth-Consortium/EC-Earth3/historical/r1i1p1f1/day/{var}/gr/v20200310/"
)
PROXY_LEVEL_PA: Final = 100000.0

_NOLEAP_CUM: Final = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365])
_UNIT_DAYS: Final = {"days": 1.0, "hours": 1 / 24, "minutes": 1 / 1440, "seconds": 1 / 86400}
_UNITS_RE: Final = re.compile(
    r"^\s*(days|hours|minutes|seconds)\s+since\s+(\d{1,4})-(\d{1,2})-(\d{1,2})"
    r"(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2}(?:\.\d*)?))?)?"
)

OpenStore = Callable[[str], xr.Dataset]


def open_pangeo_store(path: str) -> xr.Dataset:
    """Open a Pangeo CMIP6 Zarr store lazily, anonymous GCS, times left undecoded."""
    return xr.open_zarr(path, storage_options={"token": "anon"}, consolidated=True, decode_times=False)


def decode_cf_time(values: np.ndarray, units: str, calendar: str) -> tuple[np.ndarray, np.ndarray]:
    """CF time numbers -> (``datetime64[ns]`` dates at 00 UTC, keep mask).

    Supports ``standard``/``gregorian``/``proleptic_gregorian``, ``noleap``/``365_day``
    and ``360_day``. Only the calendar day is kept (the time of day is dropped),
    which suits daily means. In ``360_day`` the dates 29 and 30 February do not
    exist in the real calendar; they are returned as NaT with ``keep = False``.
    """
    m = _UNITS_RE.match(units)
    if not m:
        raise ValueError(f"unsupported time units {units!r}")
    scale = _UNIT_DAYS[m.group(1)]
    y0, m0, d0 = (int(g) for g in m.groups()[1:4])
    hh, mm, ss = (float(g) if g else 0.0 for g in m.groups()[4:])
    ref_frac = (hh * 3600 + mm * 60 + ss) / 86400  # reference time of day, e.g. 12:00 -> 0.5
    days = np.floor(np.asarray(values, dtype="float64") * scale + ref_frac + 1e-9).astype("int64")
    cal = calendar.lower()
    n = days.size
    if cal in ("standard", "gregorian", "proleptic_gregorian"):
        origin = np.datetime64(f"{y0:04d}-{m0:02d}-{d0:02d}", "D")
        return (origin + days.astype("timedelta64[D]")).astype("datetime64[ns]"), np.ones(n, bool)
    if cal in ("noleap", "365_day"):
        idx = y0 * 365 + _NOLEAP_CUM[m0 - 1] + d0 - 1 + days
        year, doy = np.divmod(idx, 365)
        month = np.searchsorted(_NOLEAP_CUM, doy, side="right")
        day = doy - _NOLEAP_CUM[month - 1] + 1
        keep = np.ones(n, bool)
    elif cal == "360_day":
        idx = y0 * 360 + (m0 - 1) * 30 + d0 - 1 + days
        year, rem = np.divmod(idx, 360)
        month, day = rem // 30 + 1, rem % 30 + 1
        keep = ~((month == 2) & (day > 28)) & ~(day > 30)
    else:
        raise ValueError(f"unsupported calendar {calendar!r}")
    out = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    ym = (year - 1970) * 12 + (month - 1)
    out[keep] = (
        ym[keep].astype("datetime64[M]").astype("datetime64[D]") + (day[keep] - 1).astype("timedelta64[D]")
    ).astype("datetime64[ns]")
    return out, keep


def _level(ds: xr.Dataset, var: str, level_pa: float) -> xr.DataArray:
    plev = np.asarray(ds["plev"].values, dtype="float64")
    hit = np.where(np.isclose(plev, level_pa))[0]
    if hit.size != 1:
        raise ValueError(f"{level_pa:g} Pa not in plev {plev.tolist()}")
    units = ds[var].attrs.get("units")
    if units != "m s-1":
        raise ValueError(f"{var}: units {units!r}, expected 'm s-1'")
    return ds[var].isel(plev=int(hit[0]))


def _decode(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    t = ds["time"]
    return decode_cf_time(t.values, t.attrs["units"], t.attrs.get("calendar", "standard"))


def load_cmip6_wind(
    start: datetime,
    end: datetime,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    cache_dir: str | Path = "data/cmip6",
    store_template: str = STORE_TEMPLATE,
    level_pa: float = PROXY_LEVEL_PA,
    label: str = "EC-Earth3_r1i1p1f1",
    open_store: OpenStore | None = None,
) -> xr.Dataset:
    """Canonical CMIP6 daily-mean wind at ``level_pa`` for days in ``[start, end)``, cached as local Zarr.

    ``store_template`` contains ``{var}``, filled with ``ua`` and ``va``.
    ``open_store`` lets tests inject in-memory datasets.
    """
    if any((t.hour, t.minute, t.second, t.microsecond) != (0, 0, 0, 0) for t in (start, end)):
        raise ValueError("start and end must be whole days (00 UTC); the cache key holds dates only")
    cache_dir = Path(cache_dir)
    key = (
        f"cmip6_{label}_{start:%Y%m%d}_{end:%Y%m%d}"
        f"_lat{lat_min:g}_{lat_max:g}_lon{lon_min:g}_{lon_max:g}_p{level_pa:g}.zarr"
    )
    path = cache_dir / key
    if path.exists():
        log.info("cmip6 cache hit %s", path)
        cached = validate_canonical(xr.open_zarr(path, consolidated=True))
        if cached.attrs.get("store_ua") != store_template.format(var="ua"):
            raise ValueError(f"{path} was built from {cached.attrs.get('store_ua')!r}; use another label")
        return cached
    if start >= end:
        raise ValueError("start must be before end")

    open_store = open_store or open_pangeo_store
    src = {v: open_store(store_template.format(var=v)) for v in ("ua", "va")}
    times, keep = _decode(src["ua"])
    t_va, keep_va = _decode(src["va"])
    if not (np.array_equal(keep, keep_va) and np.array_equal(times[keep], t_va[keep_va])):
        raise ValueError("ua and va time axes differ")
    sel = np.where(keep & (times >= np.datetime64(start)) & (times < np.datetime64(end)))[0]
    if sel.size == 0:
        raise ValueError(f"no CMIP6 days in [{start}, {end})")

    ds = xr.Dataset(attrs={"source": "cmip6"})
    for name, var in (("u100", "ua"), ("v100", "va")):
        da = _level(src[var], var, level_pa).isel(time=sel)
        da = da.drop_vars([c for c in da.coords if c not in ("lat", "lon")])
        ds[name] = da.assign_coords(time=times[sel]).transpose("time", "lat", "lon")
    ds = ds.sortby("lat", ascending=False)
    ds = subset_domain(roll_longitude(ds), lat_min, lat_max, lon_min, lon_max).load()

    proxy = f"{level_pa / 100:g} hPa daily-mean wind"
    for name, what in (("u100", "eastward"), ("v100", "northward")):
        ds[name].attrs = {"units": "m s-1", "long_name": f"daily-mean {what} wind", "proxy": proxy}
    ds["ws100"] = np.hypot(ds["u100"], ds["v100"])
    ds["ws100"].attrs = {
        "units": "m s-1",
        "long_name": "speed of the daily-mean wind components",
        "proxy": proxy,
    }
    cal = src["ua"]["time"].attrs.get("calendar", "standard")
    ds.attrs.update(
        store_ua=store_template.format(var="ua"),
        store_va=store_template.format(var="va"),
        calendar=cal,
        cadence="daily mean of components; time = day start",
        dropped_nonexistent_days=int((~keep).sum()),
    )
    validate_canonical(ds)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{path.name}.", suffix=".tmp", dir=cache_dir))
    try:
        ds.to_zarr(tmp, mode="w", consolidated=True)
        try:
            tmp.rename(path)
        except OSError:  # another run published the same window first
            if not path.exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return validate_canonical(xr.open_zarr(path, consolidated=True))
