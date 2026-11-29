"""Time and grid aggregation of canonical wind fields, used to compare sources on a common footing."""

from __future__ import annotations

import numpy as np
import xarray as xr

from eurogrid.contract import validate_canonical


def daily_mean_wind(ds: xr.Dataset) -> xr.Dataset:
    """Daily-mean ``u100``/``v100`` and the speed of those means, as CMIP6 ``day`` data are built.

    The speed of mean components is never larger than the mean of the speeds,
    so this isolates the low bias that daily-mean CMIP6 winds carry.
    """
    validate_canonical(ds)
    out = ds[["u100", "v100"]].resample(time="1D").mean()
    days = np.unique(ds["time"].values.astype("datetime64[D]")).astype("datetime64[ns]")
    out = out.sel(time=days)  # resample fills gaps (e.g. Mar-Nov between winters) with empty days
    out["ws100"] = np.hypot(out["u100"], out["v100"])
    for name in ("u100", "v100", "ws100"):
        out[name].attrs = {**ds[name].attrs, "units": "m s-1"}
    out.attrs = {**ds.attrs, "cadence": "daily mean of components; time = day start"}
    return validate_canonical(out)


def coarsen_area_weighted(ds: xr.Dataset, factor: int) -> xr.Dataset:
    """Block-average ``u100``/``v100`` over ``factor x factor`` cells with cos(lat) weights, then speed.

    Incomplete edge blocks are dropped. NaNs are ignored within a block; a block
    with no valid cell is NaN. New coordinates are the weighted mean latitude and
    mean longitude of each block.
    """
    validate_canonical(ds)
    if factor < 1:
        raise ValueError("factor must be >= 1")
    w = np.cos(np.deg2rad(ds["lat"])).broadcast_like(ds["u100"].isel(time=0, drop=True))
    blocks = {"lat": factor, "lon": factor}
    out = xr.Dataset(attrs={**ds.attrs, "grid_coarsened": f"{factor}x{factor} area-weighted block mean"})
    for name in ("u100", "v100"):
        valid = ds[name].notnull()
        num = (ds[name].fillna(0) * w).coarsen(blocks, boundary="trim").sum()
        den = (valid * w).coarsen(blocks, boundary="trim").sum()
        out[name] = (num / den.where(den > 0)).assign_attrs(ds[name].attrs)
    nlat, nlon = (ds.sizes["lat"] // factor) * factor, (ds.sizes["lon"] // factor) * factor
    lat = ds["lat"].values[:nlat].reshape(-1, factor)
    wlat = np.cos(np.deg2rad(lat))
    lat_c = (wlat * lat).sum(axis=1) / wlat.sum(axis=1)
    lon_c = ds["lon"].values[:nlon].reshape(-1, factor).mean(axis=1)
    out = out.assign_coords(lat=lat_c, lon=lon_c)
    out["ws100"] = np.hypot(out["u100"], out["v100"]).assign_attrs(ds["ws100"].attrs)
    return validate_canonical(out)
