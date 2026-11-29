# EuroGrid-Climate-Dynamics

Does a kilometre-scale coupled climate model (EERIE IFS-FESOM2) reproduce
observed Euro-Atlantic blocking and European wind-drought statistics, and
what would that imply for German renewable generation at mid-century?

**How it is built:** a one-page overview of the data pipeline (sources, dataset contract, caching, tests and CI) is in [`docs/engineering_overview.html`](docs/engineering_overview.html), published at https://tunahim.github.io/EuroGrid-Climate-Dynamics/engineering_overview.html once GitHub Pages is enabled.

## The claim this repository makes

We build and validate a blocking / Dunkelflaute / ramp-rate pipeline on
ERA5 reanalysis and SMARD (German TSO) generation observations, then run the
*same* diagnostics on the EERIE `ifs-fesom2-sr` historical simulation to
evaluate its Euro-Atlantic blocking against reanalysis. A projection under
SSP2-4.5 is reported only alongside the historical bias that qualifies it.

We do **not** claim that ocean coupling causes or controls blocking
persistence: that requires a coupled-vs-uncoupled experiment pair, which is
out of scope for v1.

## Things that are true about the data (verified 2026-09-21)

- ERA5 provides hourly, true 100 m winds (`100u`, `100v`) on a 0.25° grid.
  Z500 lives in a *different* (pressure-level) ARCO store.
- EERIE `gr025` atmosphere output is **6-hourly** and has **no 100 m wind**.
  We use the 1000 hPa level (925 hPa as an upper bracket) as a hub-height
  proxy, report its actual height from `z/g`, and use it only for
  blocked-state and drought composites, flagging samples where the level is
  underground. A blanket `sp >= 1000 hPa` mask is deliberately *not* used:
  it deletes cyclone cases and biases wind statistics low.
- Consequently, 1 h / 3 h ramp rates come from ERA5 and SMARD only. The
  aliasing incurred by 6-hourly sampling is quantified as a result.
- EERIE `gr025` arrays are flattened (`value` = 1440 x 721, C-order, lat
  90 -> -90, lon 0 -> 179.75 then -180 -> -0.25). Stored chunks are
  `[3 time, 3 level, global]`, so spatial subsetting saves no bandwidth; we
  crop once and cache locally.
- `gr025` is a 0.25° regridded product. Nothing here is a km-scale analysis
  unless a native-resolution case study is added (stretch goal).

## Data sources and access

| Data | Source | Access in this repository |
|---|---|---|
| ERA5 hourly 100 m wind and Z500 | ARCO-ERA5 on Google Cloud (`gs://gcp-public-data-arco-era5`) | Read anonymously as cloud Zarr with xarray; the cropped window is cached once as local Zarr (`src/eurogrid/data/era5.py`) |
| German generation and installed capacity by TSO zone | SMARD (Bundesnetzagentur) | JSON endpoints fetched per week and cached as Parquet with Polars (`src/eurogrid/data/smard.py`) |
| EERIE IFS-FESOM2-SR historical (`hist-1950`, 0.25° regridded `gr025`) | DKRZ EERIE cloud, `https://km-scale-cloud.dkrz.de/datasets/<id>/zarr` (Zarr v3) | `u`, `v` at 1000 hPa (hub-height proxy; no 100 m wind in the store) and `sp`, 6-hourly instantaneous, DJF 2009/10–2013/14 (1,804 steps). Chunks span the globe, so ~19 GB is transferred for a small cropped cache. Chunks are read directly over HTTP and zstd-decoded from the array metadata, because the project pins `zarr<3` (`src/eurogrid/data/eerie.py`). SSP2-4.5 not loaded. |

Every loader returns the same canonical `(time, lat, lon)` dataset contract, which is checked in the offline test suite.

## Layout

```
config/settings.yaml      domain, periods, dataset ids, verified store facts, diagnostic parameters
src/eurogrid/contract.py  canonical (time, lat, lon) dataset contract every loader must satisfy
src/eurogrid/data/        loaders: smard, era5, eerie, cmip6   (phases 01, 02, 06)
src/eurogrid/diagnostics/ blocking, dunkelflaute, ramp_rates   (phase 04)
src/eurogrid/models/      wind -> generation transfer          (phase 03)
src/eurogrid/biasadjust.py empirical quantile mapping (fit / apply, no I/O)
src/eurogrid/resample.py  daily-mean wind components, area-weighted grid coarsening
src/eurogrid/plotting.py  shared figure style, map and caption helpers
dashboard/                thin Streamlit app                   (planned, phase 05)
tests/                    offline; CI runs with sockets disabled
notebooks/                01_data  02_wind_to_power  03_blocking  04_dunkelflaute  05_eerie_bias_adjustment
                          06_cmip6_and_resolution
```

## Notebooks (read in order, ~30 min)

- `notebooks/01_data.ipynb` — what ERA5 and SMARD data were downloaded, domain, coverage and quality checks.
- `notebooks/02_wind_to_power.ipynb` — ERA5 100 m wind → capacity factor through the transfer model, validated against SMARD.
- `notebooks/03_blocking.ipynb` — TM1990 blocking detection on five DJF winters, blocked-day frequency vs longitude.
- `notebooks/04_dunkelflaute.ipynb` — capacity-weighted renewable droughts in ERA5 vs SMARD and their overlap with blocking.
- `notebooks/05_eerie_bias_adjustment.ipynb` — EERIE 1000 hPa wind (0.25° regridded, 6-hourly) vs ERA5 for German winter wind droughts, raw and after monthly quantile mapping.
- `notebooks/06_cmip6_and_resolution.ipynb` — one CMIP6 model (EC-Earth3, daily 1000 hPa wind) vs EERIE vs ERA5 for the same wind droughts, raw, plus sensitivity of ERA5 and EERIE drought statistics to output grid spacing (0.25° vs 1°).

## Build order and gates

| Phase | Deliverable | Gate |
|---|---|---|
| 00 | scaffold, dataset contract, CI | green CI, contract assertions tested |
| 01 | SMARD client + installed capacity | Jan 2023 and Nov–Dec 2024 cached, offline fixtures |
| 02 | ERA5 loader (100 m winds, Z500) | one wind map that looks like Europe |
| 03 | transfer function + SMARD validation — done, see `notebooks/02_wind_to_power.ipynb` | bias/correlation figure by zone |
| 04 | TM1990 blocking (5-winter ERA5, `notebooks/03_blocking.ipynb`), Dunkelflaute (`notebooks/04_dunkelflaute.ipynb`); ramps + aliasing pending | blocking frequency vs longitude compared to published climatology |
| 05 | thin dashboard | builds headless |
| 06 | EERIE historical evaluation — partly done: EERIE historical wind loader and wind-drought evaluation (`notebooks/05_eerie_bias_adjustment.ipynb`); one CMIP6 model (EC-Earth3) and sensitivity to output grid spacing (`notebooks/06_cmip6_and_resolution.ipynb`); EERIE blocking not done | model-vs-reanalysis figure, below-ground fraction reported |
| 06b | bias adjustment — done for EERIE 1000 hPa wind: monthly per-cell empirical quantile mapping to ERA5 100 m, split-sample (`src/eurogrid/biasadjust.py`) | evaluated only on winters not used in the fit |
| 07 | SSP2-4.5 projection (gated on 06) | historical bias attached to every future statistic |

## Development

```
conda env create -f environment.yml && conda activate eurogrid
pytest          # network disabled
ruff check . && ruff format --check .
```

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: see *Data sources and access*; third-party data keep their own terms.
