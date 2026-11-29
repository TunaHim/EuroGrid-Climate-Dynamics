import json
from datetime import datetime

import numcodecs
import numpy as np
import pytest

from eurogrid.contract import validate_canonical
from eurogrid.data.eerie import UnsupportedZarrError, V3Array, load_eerie_wind, open_group

BASE = "https://example.invalid/datasets"
BOX = dict(lat_min=-30, lat_max=60, lon_min=-90, lon_max=90)
LAT = np.arange(90, -90.1, -30.0)  # 7 rows
LON_ROW = np.r_[np.arange(0, 180, 30.0), np.arange(-180, 0, 30.0)]  # EERIE order: 0..150 then -180..-30
LEVELS = np.array([500, 925, 1000], dtype="<i8")
NT = 16  # 6-hourly from 2010-01-01T00


def _meta(shape, chunks, dtype, endian="little", codecs=("bytes", "zstd"), units=None, fill="NaN"):
    cod = [{"name": "bytes", "configuration": {"endian": endian}}]
    cod += [{"name": "zstd", "configuration": {"level": 0}}] if "zstd" in codecs else []
    cod += [{"name": c} for c in codecs if c not in ("bytes", "zstd")]
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunks)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill if dtype.startswith("float") else 0,
        "codecs": cod,
        "attributes": {"units": units} if units else {},
    }


def _encode(arr: np.ndarray, endian: str = "little") -> bytes:
    a = arr.astype(arr.dtype.newbyteorder("<" if endian == "little" else ">"))
    return numcodecs.Zstd().encode(a.tobytes())


class FakeStore:
    """A dict of URL -> bytes standing in for the DKRZ HTTP server; records every request."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.requests: list[str] = []

    def __call__(self, url):
        self.requests.append(url)
        return self.files.get(url)

    def add_group(self, name, arrays):
        url = f"{BASE}/{name}/zarr"
        meta = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": {"kind": "inline"}}
        meta["consolidated_metadata"]["metadata"] = {k: m for k, (m, _) in arrays.items()}
        self.files[f"{url}/zarr.json"] = json.dumps(meta).encode()
        for k, (_m, chunks) in arrays.items():
            for idx, data in chunks.items():
                self.files[f"{url}/{k}/c/" + "/".join(map(str, idx))] = _encode(data)


def _coords(n):
    lat = np.repeat(LAT, LON_ROW.size)
    lon = np.tile(np.where(LON_ROW < 0, LON_ROW + 360, LON_ROW), LAT.size) % 360
    lon = np.where(lon >= 180, lon - 360, lon)  # stored as 0..150, -180..-30 like EERIE
    t = (np.datetime64("2010-01-01T00", "ns") + np.arange(n) * np.timedelta64(6, "h")).astype("<i8")
    return lat, lon, t


def fake_eerie() -> FakeStore:
    lat, lon, t = _coords(NT)
    nf = lat.size
    # u = wrapped longitude at 1000 hPa (other levels -999), v = 4, sp alternates around 1000 hPa by row.
    u = np.full((NT, 3, nf), -999.0, dtype="<f4")
    u[:, 2, :] = lon
    v = np.full((NT, 3, nf), 4.0, dtype="<f4")
    sp = np.broadcast_to(np.where(np.arange(nf) % 2 == 0, 99000.0, 101000.0), (NT, nf)).astype("<f4")

    def coord_arrays():
        return {
            "lat": (_meta([nf], [nf], "float64", units="degrees_north"), {(0,): lat}),
            "lon": (_meta([nf], [nf], "float64", units="degrees_east"), {(0,): lon}),
            "time": (
                _meta([NT], [NT], "int64", units="nanoseconds since 1970-01-01"),
                {(0,): t},
            ),
        }

    store = FakeStore()
    tc3 = 3  # NT=16 -> last chunk is partial, padded with fill like a real edge chunk
    chunks_u, chunks_v = {}, {}
    for c in range(-(-NT // tc3)):
        blk_u = np.full((tc3, 3, nf), np.nan, dtype="<f4")
        blk_v = blk_u.copy()
        n = min(tc3, NT - c * tc3)
        blk_u[:n], blk_v[:n] = u[c * tc3 : c * tc3 + n], v[c * tc3 : c * tc3 + n]
        chunks_u[(c, 0, 0)], chunks_v[(c, 0, 0)] = blk_u, blk_v
    store.add_group(
        "h3",
        {
            **coord_arrays(),
            "level": (_meta([3], [3], "int64"), {(0,): LEVELS}),
            "u": (_meta([NT, 3, nf], [tc3, 3, nf], "float32", units="m s**-1"), chunks_u),
            "v": (_meta([NT, 3, nf], [tc3, 3, nf], "float32", units="m s**-1"), chunks_v),
        },
    )
    chunks_sp = {(c, 0): np.resize(sp[c * 12 : c * 12 + 12], (12, nf)) for c in range(-(-NT // 12))}
    store.add_group(
        "h2",
        {**coord_arrays(), "sp": (_meta([NT, nf], [12, nf], "float32", units="Pa"), chunks_sp)},
    )
    return store


def load(tmp_path, store, start=datetime(2010, 1, 1), end=datetime(2010, 1, 4)):
    return load_eerie_wind(
        start, end, **BOX, cache_dir=tmp_path, base_url=BASE, dataset_3d="h3", dataset_2d="h2", fetch=store
    )


def test_decode_little_and_big_endian_and_missing_chunk():
    data = np.arange(12, dtype="float32").reshape(3, 4)
    for endian in ("little", "big"):
        arr = V3Array.from_metadata("u", _meta([3, 4], [3, 4], "float32", endian=endian))
        np.testing.assert_array_equal(arr.decode(_encode(data, endian)), data)
    arr = V3Array.from_metadata("u", _meta([3, 4], [3, 4], "float32"))
    assert np.isnan(arr.decode(None)).all()  # missing chunk -> fill value
    assert arr.chunk_url((1, 0)) == "u/c/1/0"


def test_unsupported_codec_or_grid_fails_loudly():
    with pytest.raises(UnsupportedZarrError, match="codecs"):
        V3Array.from_metadata("u", _meta([3], [3], "float32", codecs=("bytes", "zstd", "crc32c")))
    with pytest.raises(UnsupportedZarrError, match="codecs"):
        V3Array.from_metadata("u", _meta([3], [3], "float32", codecs=("bytes", "gzip")))
    bad = _meta([3], [3], "float32")
    bad["chunk_grid"]["name"] = "rectilinear"
    with pytest.raises(UnsupportedZarrError, match="chunk grid"):
        V3Array.from_metadata("u", bad)


def test_open_group_requires_v3_consolidated():
    store = FakeStore()
    store.files[f"{BASE}/x/zarr/zarr.json"] = json.dumps({"zarr_format": 2}).encode()
    with pytest.raises(UnsupportedZarrError, match="zarr_format"):
        open_group(f"{BASE}/x/zarr", store)


def test_load_eerie_contract_roll_units_below_ground(tmp_path):
    ds = load(tmp_path, fake_eerie())
    validate_canonical(ds)
    assert ds.attrs["source"] == "eerie"
    assert ds.sizes["time"] == 12  # half-open [Jan 1, Jan 4) at 6 h
    assert set(ds.data_vars) == {"u100", "v100", "ws100", "sp", "below_ground"}
    assert ds.lon.values.min() >= -90 and ds.lon.values.max() <= 90 and np.all(np.diff(ds.lon) > 0)
    assert ds.lat.values.max() <= 60 and ds.lat.values.min() >= -30
    # 1000 hPa slot was picked (not -999) and values travelled with their longitude through the roll
    np.testing.assert_allclose(ds["u100"].isel(time=0, lat=0).values, ds.lon.values)
    np.testing.assert_allclose(ds["ws100"].isel(time=0), np.hypot(ds["u100"].isel(time=0), 4.0))
    assert ds["u100"].attrs["proxy"] == "1000 hPa wind" and ds["ws100"].attrs["units"] == "m s-1"
    assert ds["sp"].attrs["units"] == "Pa" and ds["below_ground"].attrs["units"] == "1"
    np.testing.assert_array_equal(ds["below_ground"].values, (ds["sp"].values < 100000).astype("int8"))
    assert set(np.unique(ds["below_ground"].values)) == {0, 1}


def test_load_eerie_reads_across_partial_edge_chunk(tmp_path):
    ds = load(tmp_path, fake_eerie(), start=datetime(2010, 1, 3), end=datetime(2010, 1, 5))
    assert ds.sizes["time"] == 8  # steps 8..15; steps 15-17 sit in a NaN-padded edge chunk
    assert not np.isnan(ds["u100"].values).any()


def test_load_eerie_reuses_cache(tmp_path):
    first = load(tmp_path, fake_eerie())
    empty = FakeStore()  # any request would fail: nothing to serve
    again = load(tmp_path, empty)
    assert empty.requests == []
    np.testing.assert_array_equal(again["ws100"].values, first["ws100"].values)
    assert len(list(tmp_path.glob("eerie_*.zarr"))) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_load_eerie_rejects_wrong_units_and_empty_window(tmp_path):
    store = fake_eerie()
    meta = json.loads(store.files[f"{BASE}/h2/zarr/zarr.json"])
    meta["consolidated_metadata"]["metadata"]["sp"]["attributes"]["units"] = "hPa"
    store.files[f"{BASE}/h2/zarr/zarr.json"] = json.dumps(meta).encode()
    with pytest.raises(UnsupportedZarrError, match="units"):
        load(tmp_path, store)
    with pytest.raises(ValueError, match="no EERIE timesteps"):
        load(tmp_path, fake_eerie(), start=datetime(2011, 1, 1), end=datetime(2011, 1, 2))
