"""EERIE loader: IFS-FESOM2-SR historical run (DKRZ km-scale cloud) -> canonical dataset, cached locally.

Store facts verified 2026-11-29 against
``https://km-scale-cloud.dkrz.de/datasets/<id>/zarr`` for the ``hist-1950``
``gr025`` datasets in ``config/settings.yaml``:

* The stores are **Zarr v3** (group ``zarr.json`` with inline consolidated
  metadata). The project pins ``zarr<3``, so this module reads the chunks
  directly over HTTP. Codecs, dtype, endianness, fill value, chunk grid and
  chunk-key encoding are read from each array's metadata; anything other than
  ``bytes`` + ``zstd`` raises :class:`UnsupportedZarrError`.
* The time axis runs 1970-01-01 06 UTC -> 2014-12-31 18 UTC, 6-hourly
  instantaneous (00/06/12/18 UTC), despite the dataset name.
* Fields are on the 0.25 deg regridded grid (``gr025``), stored as one
  flattened ``value`` dimension (721 x 1440, C-order, lat 90 -> -90, lon
  0 -> 179.75 then -180 -> -0.25). Every chunk spans the whole globe:
  ``[3 time, 3 level, value]`` for 3-D, ``[12 time, value]`` for 2-D.
* There is no 100 m wind. The 1000 hPa ``u``/``v`` are used as a hub-height
  proxy (``attrs["proxy"] = "1000 hPa wind"``). The level has no missing
  values: where it lies below the surface it is extrapolated, which is why
  ``below_ground`` (``sp < 100000 Pa``) is flagged, not masked.

Output follows :mod:`eurogrid.contract`: ``u100``, ``v100``, ``ws100``, ``sp``
and ``below_ground`` on ``(time, lat, lon)`` cropped to the requested box,
``attrs["source"] = "eerie"``. Each window is persisted once to a local Zarr
under ``cache_dir`` and re-opened from there afterwards.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time as _time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

import numcodecs
import numpy as np
import requests
import xarray as xr

from eurogrid.contract import reshape_flat_grid, roll_longitude, subset_domain, validate_canonical

log = logging.getLogger(__name__)

BASE_URL: Final = "https://km-scale-cloud.dkrz.de/datasets"
HIST_3D: Final = "ifs-fesom2-sr.hist-1950.v20240304.atmos.gr025.3D_6hourly"
HIST_2D: Final = "ifs-fesom2-sr.hist-1950.v20240304.atmos.gr025.2D_6hourly_instant"
PROXY_LEVEL_HPA: Final = 1000
BELOW_GROUND_PA: Final = 100000.0
TIME_UNITS: Final = "nanoseconds since 1970-01-01"

#: Units the source arrays must carry, per variable.
SOURCE_UNITS: Final[dict[str, str]] = {"u": "m s**-1", "v": "m s**-1", "sp": "Pa"}

Fetch = Callable[[str], "bytes | None"]


class UnsupportedZarrError(ValueError):
    """Raised when array metadata uses a feature this reader does not implement."""


def http_fetcher(retries: int = 6, timeout: float = 300.0) -> Fetch:
    """Return ``fetch(url) -> bytes | None`` with retries; ``None`` means HTTP 404 (missing chunk)."""
    session = requests.Session()

    def fetch(url: str) -> bytes | None:
        for attempt in range(retries + 1):
            try:
                r = session.get(url, timeout=timeout)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r.content
            except requests.RequestException:
                if attempt == retries:
                    raise
                _time.sleep(min(2**attempt, 60))
        raise AssertionError("unreachable")

    return fetch


@dataclass(frozen=True)
class V3Array:
    """One Zarr v3 array, described by its ``zarr.json`` metadata, readable chunk by chunk."""

    url: str
    shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    dtype: np.dtype
    fill_value: float | int
    separator: str
    key_prefix: str
    zstd: bool
    attrs: dict

    @classmethod
    def from_metadata(cls, url: str, meta: dict) -> V3Array:
        if meta.get("zarr_format", 3) != 3 or meta.get("node_type") != "array":
            raise UnsupportedZarrError(f"{url}: not a Zarr v3 array")
        grid = meta["chunk_grid"]
        if grid.get("name") != "regular":
            raise UnsupportedZarrError(f"{url}: chunk grid {grid.get('name')!r} not supported")
        enc = meta.get("chunk_key_encoding", {"name": "default"})
        sep = enc.get("configuration", {}).get("separator", "/" if enc["name"] == "default" else ".")
        if enc["name"] not in ("default", "v2"):
            raise UnsupportedZarrError(f"{url}: chunk key encoding {enc['name']!r} not supported")
        codecs = meta.get("codecs", [])
        names = [c["name"] for c in codecs]
        if names not in (["bytes", "zstd"], ["bytes"]):
            raise UnsupportedZarrError(f"{url}: codecs {names} not supported (only bytes + zstd)")
        endian = codecs[0].get("configuration", {}).get("endian", "little")
        dtype = np.dtype(meta["data_type"]).newbyteorder("<" if endian == "little" else ">")
        fill = meta.get("fill_value")
        fill = np.nan if fill in ("NaN", None) and dtype.kind == "f" else fill
        return cls(
            url=url,
            shape=tuple(meta["shape"]),
            chunk_shape=tuple(grid["configuration"]["chunk_shape"]),
            dtype=dtype,
            fill_value=fill,
            separator=sep,
            key_prefix="c" + sep if enc["name"] == "default" else "",
            zstd=names == ["bytes", "zstd"],
            attrs=meta.get("attributes", {}),
        )

    def chunk_url(self, index: tuple[int, ...]) -> str:
        return f"{self.url}/{self.key_prefix}{self.separator.join(str(i) for i in index)}"

    def decode(self, raw: bytes | None) -> np.ndarray:
        """Decode one stored chunk; a missing chunk (``None``) is all ``fill_value``."""
        if raw is None:
            return np.full(self.chunk_shape, self.fill_value, dtype=self.dtype.newbyteorder("="))
        data = numcodecs.Zstd().decode(raw) if self.zstd else raw
        arr = np.frombuffer(data, dtype=self.dtype)
        if arr.size != int(np.prod(self.chunk_shape)):
            raise UnsupportedZarrError(
                f"{self.url}: chunk has {arr.size} values, expected {self.chunk_shape}"
            )
        return arr.reshape(self.chunk_shape).astype(self.dtype.newbyteorder("="))

    def read_chunk(self, index: tuple[int, ...], fetch: Fetch) -> np.ndarray:
        return self.decode(fetch(self.chunk_url(index)))

    def read_all(self, fetch: Fetch) -> np.ndarray:
        """Read a small array that is stored in one chunk (coordinates)."""
        if self.chunk_shape != self.shape:
            raise UnsupportedZarrError(f"{self.url}: read_all needs a single-chunk array")
        return self.read_chunk((0,) * len(self.shape), fetch)


def open_group(url: str, fetch: Fetch) -> dict[str, V3Array]:
    """Arrays of a Zarr v3 group, from the group's inline consolidated metadata."""
    raw = fetch(f"{url}/zarr.json")
    if raw is None:
        raise FileNotFoundError(f"{url}/zarr.json")
    meta = json.loads(raw)
    if meta.get("zarr_format") != 3:
        raise UnsupportedZarrError(f"{url}: zarr_format={meta.get('zarr_format')!r}, expected 3")
    members = (meta.get("consolidated_metadata") or {}).get("metadata")
    if not members:
        raise UnsupportedZarrError(f"{url}: no inline consolidated metadata")
    out = {}
    for name, m in members.items():
        if m.get("node_type") == "array":
            out[name] = V3Array.from_metadata(f"{url}/{name}", m)
    return out


def _times(arr: V3Array, fetch: Fetch) -> np.ndarray:
    units = arr.attrs.get("units")
    if units != TIME_UNITS:
        raise UnsupportedZarrError(f"time units {units!r}, expected {TIME_UNITS!r}")
    return arr.read_all(fetch).astype("int64").astype("datetime64[ns]")


def _check_units(arrays: dict[str, V3Array]) -> None:
    for name, units in SOURCE_UNITS.items():
        got = arrays[name].attrs.get("units")
        if got != units:
            raise UnsupportedZarrError(f"{name}: units {got!r}, expected {units!r}")


def _read_steps(
    arr: V3Array,
    steps: np.ndarray,
    flat_idx: np.ndarray,
    fetch: Fetch,
    max_concurrency: int,
    level_index: int | None = None,
) -> np.ndarray:
    """Values at time indices ``steps`` (and one level), cropped to ``flat_idx``: ``(len(steps), n)``."""
    tchunk = arr.chunk_shape[0]
    out = np.empty((steps.size, flat_idx.size), dtype="float32")
    groups = {c: np.where(steps // tchunk == c)[0] for c in np.unique(steps // tchunk)}

    def work(c: int) -> None:
        if level_index is None:
            chunk = arr.read_chunk((int(c), 0), fetch)
        else:
            lc = arr.chunk_shape[1]
            chunk = arr.read_chunk((int(c), level_index // lc, 0), fetch)[:, level_index % lc]
        rows = groups[c]
        out[rows] = chunk[steps[rows] % tchunk][:, flat_idx]

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        list(pool.map(work, groups))
    return out


def load_eerie_wind(
    start: datetime,
    end: datetime,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    cache_dir: str | Path = "data/eerie",
    base_url: str = BASE_URL,
    dataset_3d: str = HIST_3D,
    dataset_2d: str = HIST_2D,
    level_hpa: int = PROXY_LEVEL_HPA,
    max_concurrency: int = 4,
    retries: int = 6,
    fetch: Fetch | None = None,
) -> xr.Dataset:
    """Canonical EERIE 1000 hPa wind + ``sp`` + ``below_ground`` for ``[start, end)``, cached as local Zarr.

    ``fetch`` lets tests inject a stand-in for HTTP. The cache key covers the
    window, box and level, so a different request never reads a stale file.
    """
    cache_dir = Path(cache_dir)
    key = (
        f"eerie_{start:%Y%m%dT%H}_{end:%Y%m%dT%H}"
        f"_lat{lat_min:g}_{lat_max:g}_lon{lon_min:g}_{lon_max:g}_p{level_hpa}.zarr"
    )
    path = cache_dir / key
    if path.exists():
        log.info("eerie cache hit %s", path)
        return validate_canonical(xr.open_zarr(path, consolidated=True))
    if start >= end:
        raise ValueError("start must be before end")

    fetch = fetch or http_fetcher(retries=retries)
    url3, url2 = f"{base_url}/{dataset_3d}/zarr", f"{base_url}/{dataset_2d}/zarr"
    a3, a2 = open_group(url3, fetch), open_group(url2, fetch)
    _check_units({"u": a3["u"], "v": a3["v"], "sp": a2["sp"]})

    t3 = _times(a3["time"], fetch)
    steps = np.where((t3 >= np.datetime64(start)) & (t3 < np.datetime64(end)))[0]
    if steps.size == 0:
        raise ValueError(f"no EERIE timesteps in [{start}, {end})")
    t2 = _times(a2["time"], fetch)
    if t2.size <= steps[-1] or not np.array_equal(t2[steps], t3[steps]):
        raise ValueError("2-D and 3-D EERIE time axes differ over the requested window")
    levels = a3["level"].read_all(fetch)
    if level_hpa not in levels:
        raise ValueError(f"{level_hpa} hPa not in EERIE levels {levels.tolist()}")
    li = int(np.where(levels == level_hpa)[0][0])

    lat = a3["lat"].read_all(fetch)
    lon = a3["lon"].read_all(fetch)
    wrapped = ((lon + 180.0) % 360.0) - 180.0
    flat_idx = np.where((lat >= lat_min) & (lat <= lat_max) & (wrapped >= lon_min) & (wrapped <= lon_max))[0]

    log.info("eerie fetching %d steps (%s -> %s)", steps.size, t3[steps[0]], t3[steps[-1]])
    fields = {
        "u100": _read_steps(a3["u"], steps, flat_idx, fetch, max_concurrency, li),
        "v100": _read_steps(a3["v"], steps, flat_idx, fetch, max_concurrency, li),
        "sp": _read_steps(a2["sp"], steps, flat_idx, fetch, max_concurrency),
    }
    ds = xr.Dataset(attrs={"source": "eerie"})
    for name, values in fields.items():
        da = xr.DataArray(values, dims=("time", "value"), coords={"time": t3[steps]})
        ds[name] = reshape_flat_grid(da, lat[flat_idx], lon[flat_idx])
    ds = subset_domain(roll_longitude(ds), lat_min, lat_max, lon_min, lon_max)

    proxy = f"{level_hpa} hPa wind"
    ds["u100"].attrs = {"units": "m s-1", "long_name": f"eastward wind at {level_hpa} hPa", "proxy": proxy}
    ds["v100"].attrs = {"units": "m s-1", "long_name": f"northward wind at {level_hpa} hPa", "proxy": proxy}
    ds["ws100"] = np.hypot(ds["u100"], ds["v100"])
    ds["ws100"].attrs = {"units": "m s-1", "long_name": f"wind speed at {level_hpa} hPa", "proxy": proxy}
    ds["sp"].attrs = {"units": "Pa", "long_name": "surface pressure"}
    ds["below_ground"] = (ds["sp"] < level_hpa * 100.0).astype("int8")
    ds["below_ground"].attrs = {
        "units": "1",
        "long_name": f"1 where the {level_hpa} hPa level is below the surface (sp < {level_hpa * 100} Pa)",
    }
    ds.attrs.update(
        store=url3,
        store_2d=url2,
        grid="gr025: 0.25 deg regridded output, not a km-scale analysis",
        cadence="6-hourly instantaneous",
    )
    validate_canonical(ds)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{path.name}.", suffix=".tmp", dir=cache_dir))
    try:
        ds.chunk({"time": 124}).to_zarr(tmp, mode="w", consolidated=True)
        try:
            tmp.rename(path)
        except OSError:  # another run published the same window first
            if not path.exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return validate_canonical(xr.open_zarr(path, consolidated=True))


def _main() -> None:  # pragma: no cover - thin CLI
    import argparse

    import yaml

    p = argparse.ArgumentParser(description="Populate the EERIE local Zarr cache for a window.")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True, help="exclusive")
    p.add_argument("--settings", default="config/settings.yaml")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    with open(a.settings) as f:
        cfg = yaml.safe_load(f)
    e = cfg["eerie"]
    ds = load_eerie_wind(
        datetime.fromisoformat(a.start),
        datetime.fromisoformat(a.end),
        **cfg["domain"],
        cache_dir=e["cache_dir"],
        base_url=e["base_url"],
        dataset_3d=e["datasets"]["hist_3d"],
        dataset_2d=e["datasets"]["hist_2d"],
        level_hpa=e["hub_height_proxy_level_hpa"],
        max_concurrency=e["max_concurrency"],
        retries=e["retries"],
    )
    print(ds)


if __name__ == "__main__":
    _main()
