# EuroGrid-Climate-Dynamics

**Winter blocking, wind droughts and German renewable generation: ERA5 and
SMARD as the reference, then climate-model evaluation**

**Question:** how well do climate-model simulations represent European
atmospheric blocking and winter wind-drought conditions, and what do the
differences mean for renewable-energy assessment in Germany?

This project looks at how persistent Euro-Atlantic circulation patterns
(atmospheric blocking) relate to periods of low wind and solar output in
Germany in winter.

I use ERA5 reanalysis and German grid-operator data from SMARD to build and
test diagnostics for blocking, renewable-energy droughts (Dunkelflaute) and
wind-resource variability. These form a historical reference. The same
wind-drought diagnostics are then applied to climate-model output: the EERIE
IFS-FESOM2-SR historical run and one CMIP6 model.

The longer-term question is whether high-resolution coupled simulations such
as EERIE reproduce observed blocking and wind-drought statistics, and what
that would imply for German renewable generation at mid-century (planned; no
projection has been run yet). The EERIE output used so far is a 0.25°
regridded product, so nothing here is a kilometre-scale analysis.

Much of the work is making the comparisons like for like: matching time
sampling, vertical level, grid spacing and data coverage, and reporting model
bias before interpreting any difference.

Independent personal project. It is not peer-reviewed and not an operational
energy-forecasting system.

**How it is built:** a one-page overview of the data pipeline (sources, dataset contract, caching, tests and CI) is in [`docs/engineering_overview.html`](docs/engineering_overview.html), published on GitHub Pages at https://tunahim.github.io/EuroGrid-Climate-Dynamics/engineering_overview.html. A longer status write-up is in [`docs/project-progress-report.md`](docs/project-progress-report.md).

## Posters

Two A1 posters: the scientific results, and the research software behind them.

[![Scientific poster](posters/poster_science_preview.png)](posters/poster_science.pdf)

[![Engineering poster](posters/poster_engineering_preview.png)](posters/poster_engineering.pdf)

[Scientific poster (PDF)](posters/poster_science.pdf) · [Engineering poster (PDF)](posters/poster_engineering.pdf) · [Posters tab on the website](https://tunahim.github.io/EuroGrid-Climate-Dynamics/posters/)

## Current status

| Part | Status | Where |
|---|---|---|
| ERA5 and SMARD loaders, dataset contract, caching, 86 offline tests, CI | done | `src/`, `tests/` |
| Wind-to-power transfer, validated against SMARD | done | [`02_wind_to_power`](notebooks/02_wind_to_power.ipynb) |
| TM1990 blocking on five ERA5 winters (DJF 2020/21–2024/25) | done | [`03_blocking`](notebooks/03_blocking.ipynb) |
| Dunkelflaute (wind + solar), ERA5 vs SMARD, overlap with blocking | done | [`04_dunkelflaute`](notebooks/04_dunkelflaute.ipynb) |
| EERIE historical wind droughts (0.25° regridded, 1000 hPa proxy, DJF 2009/10–2013/14), raw and with split-sample quantile mapping | done | [`05_eerie_bias_adjustment`](notebooks/05_eerie_bias_adjustment.ipynb) |
| One CMIP6 model (EC-Earth3) vs EERIE vs ERA5; 0.25° vs 1° grid-spacing sensitivity | done | [`06_cmip6_and_resolution`](notebooks/06_cmip6_and_resolution.ipynb) |
| EERIE blocking | not done | |
| Ramp rates | not done | |
| Dashboard | not done | |
| SSP2-4.5 projection | not done | |

## Results so far

Four figures, each taken from an executed notebook. Under each: what it
shows, and what it does not establish.

**1. Wind-to-power against SMARD** ([`02_wind_to_power`](notebooks/02_wind_to_power.ipynb))

![Hourly modelled vs observed wind capacity factor, onshore and offshore](docs/figures/wind_to_power_vs_smard.png)

*Shows:* ERA5 100 m wind through one generic power curve follows observed
onshore capacity factors closely (correlation 0.90–0.94 in January 2023).
Offshore is weaker; TenneT offshore is over-predicted (bias +0.18 in
Nov–Dec 2024).
*Does not establish:* a validated estimate of actual wind-farm output. One
power curve and box averages stand in for the real fleet, its availability
and curtailment.

**2. Blocking frequency by longitude** ([`03_blocking`](notebooks/03_blocking.ipynb))

![Blocked-day frequency per longitude for five DJF winters](docs/figures/blocking_frequency_longitude.png)

*Shows:* over five ERA5 winters, blocked days peak over the Atlantic–European
sector, the same shape as published TM climatologies but not the same
amplitude.
*Does not establish:* a blocking climatology. Five winters are too few, and
the persistent blocked-day share varies from 1.4% (2021–22) to 6.5%
(2022–23) between winters.

**3. Circulation during renewable droughts** ([`04_dunkelflaute`](notebooks/04_dunkelflaute.ipynb))

![Z500 anomaly composite over Dunkelflaute days](docs/figures/dunkelflaute_z500_composite.png)

*Shows:* the daily ERA5 national capacity-factor index (wind + solar) tracks
SMARD with correlation 0.96–0.98, and finds 30 droughts against SMARD's 31
(28 matched). On drought days Z500 is high over the northern North Sea (about
+97 m near Shetland) and low over the western Mediterranean (about −55 m near
Sardinia). On days with a persistent European block, 47% of days have
national capacity factor below 0.1, against 26% of all winter days.
*Does not establish:* that blocking causes droughts. It is an association in
a small, autocorrelated sample, with no significance test.

**4. ERA5 vs EERIE vs EC-Earth3 wind droughts** ([`06_cmip6_and_resolution`](notebooks/06_cmip6_and_resolution.ipynb))

![Daily national wind CF distributions and event durations for ERA5, EERIE and CMIP6](docs/figures/era5_eerie_cmip6_wind_droughts.png)

*Shows:* with all three built from daily-mean wind components, mean national
wind capacity factor is 0.28 (ERA5), 0.22 (EERIE) and 0.25 (EC-Earth3), and
wind droughts per winter are 5.0, 6.4 and 5.4. In notebook 05, raw EERIE is
close to ERA5 offshore (North Sea 0.61 vs 0.58), and quantile mapping fitted
on three winters overshoots in the two held-out winters.
*Does not establish:* a ranking of model skill or any benefit of higher
resolution. Each model is one member over five winters; the models are
free-running, so no day matches real weather; 1000 hPa wind is a proxy for
100 m and lies below ground in 62% of EERIE onshore cell-time steps; and
EC-Earth3 vs EERIE mixes model and grid differences. Wind only, no solar.

**Grid spacing (notebook 06).** Block-averaging the same ERA5 and EERIE winds
from 0.25° to 1° lowers mean national wind capacity factor by about 0.03 in
both and adds 0.8 (ERA5) and 0.6 (EERIE) wind droughts per winter. This is a
sensitivity of one set of fields to output grid spacing, not a model-resolution
experiment, and it is not evidence that a kilometre-scale model is more
accurate.

**What the bias-adjustment test showed (notebook 05).** Monthly per-cell
empirical quantile mapping was fitted on three EERIE winters against ERA5 and
tested on the other two. In the fit winters it matched ERA5 (mean national
wind capacity factor 0.35 vs 0.35). In the held-out winters it overshot (0.38
vs 0.29) and removed most wind droughts: 0.5 per winter, against 3.5 in ERA5
and 3.0 in raw EERIE. So the adjusted model was further from ERA5 than the raw
one. The reason is the short sample: EERIE is free-running, so its winters do
not correspond to the real ones. Two of the three fit winters were windy in
ERA5 (mean 0.41 and 0.38) while EERIE was not, so the mapping learned a large
upward correction that was partly real-world year-to-year variability, not
model bias. A distribution corrected over a few training winters does not
guarantee correct drought statistics in other winters; a credible correction
needs a much longer calibration period, and must always be judged on data not
used to fit it.

## The claim this repository makes

The blocking and Dunkelflaute pipeline is validated on ERA5 reanalysis and
SMARD (German TSO) generation data. The same wind-drought diagnostics have
then been run on the EERIE `ifs-fesom2-sr` historical simulation (0.25°
regridded output, 1000 hPa wind as a 100 m proxy, five DJF winters
2009/10–2013/14) and on one CMIP6 model (EC-Earth3 `r1i1p1f1`, daily wind),
together with a split-sample test of empirical quantile mapping on EERIE.
These are descriptive comparisons over five winters with one member per
model; no significance is claimed.

Not done yet: EERIE blocking, ramp rates, the dashboard and the SSP2-4.5
projection. If a projection is added, it will be reported only alongside
the historical bias that qualifies it.

I do **not** claim that ocean coupling causes or controls blocking
persistence: that requires a coupled-vs-uncoupled experiment pair, which is
out of scope for v1.

## Things that are true about the data (checked against the live stores; dates in `config/settings.yaml`)

- ERA5 provides hourly, true 100 m winds (`100u`, `100v`) on a 0.25° grid.
  Z500 lives in a *different* (pressure-level) ARCO store.
- EERIE `gr025` atmosphere output is **6-hourly** and has **no 100 m wind**.
  I use the 1000 hPa wind as a hub-height proxy and flag (from `sp`) the
  cell-time steps where that level lies below ground: 62% in the German
  onshore box, 26% North Sea, 24% Baltic over DJF 2009/10–2013/14. A blanket
  `sp >= 1000 hPa` mask is deliberately *not* used: it deletes cyclone cases
  and biases wind statistics low. `z` at 1000 hPa was not downloaded, so the
  level's actual height is not reported. Pressure-level wind is not 100 m
  wind: the height of the 1000 hPa surface changes with place and weather.
- Wind-to-power on this proxy is an indicative weather-resource
  calculation, not an estimate of actual wind-farm generation.
- Because EERIE wind is 6-hourly, 1 h / 3 h ramp rates can only come from
  ERA5 and SMARD. Ramp rates have not been computed yet.
- The EERIE stores are Zarr v3 (since 2026-11-29; they were v2 when first
  checked). The project pins `zarr<3`, so chunks are read over HTTP and
  decoded from each array's metadata.
- EERIE `gr025` arrays are flattened (`value` = 1440 x 721, C-order, lat
  90 -> -90, lon 0 -> 179.75 then -180 -> -0.25). Stored chunks are
  `[3 time, 3 level, global]`, so spatial subsetting saves no bandwidth; I
  crop once and cache locally.
- `gr025` is a 0.25° regridded product. Nothing here is a km-scale analysis
  unless a native-resolution case study is added (stretch goal).
- CMIP6 EC-Earth3 `historical` `r1i1p1f1` (Pangeo, table `day`) gives daily
  means of `ua`/`va` on a ~0.7° grid. The 1000 hPa level is extrapolated
  below ground, not masked (0% missing in all fleet boxes). Chunks span all
  levels and the globe, so five winters cost 3.4 GB for a 33 MB cache.

## Data sources and access

| Data | Source | Access in this repository |
|---|---|---|
| ERA5 hourly 100 m wind and Z500 | ARCO-ERA5 on Google Cloud (`gs://gcp-public-data-arco-era5`) | Read anonymously as cloud Zarr with xarray; the cropped window is cached once as local Zarr (`src/eurogrid/data/era5.py`). A wind-only option reads 100 m wind every 6 hours for the 2009/10–2013/14 comparison with EERIE. |
| German generation and installed capacity by TSO zone | SMARD (Bundesnetzagentur) | JSON endpoints fetched per week and cached as Parquet with Polars (`src/eurogrid/data/smard.py`) |
| EERIE IFS-FESOM2-SR historical (`hist-1950`, 0.25° regridded `gr025`) | DKRZ EERIE cloud, `https://km-scale-cloud.dkrz.de/datasets/<id>/zarr` (Zarr v3) | `u`, `v` at 1000 hPa (hub-height proxy; no 100 m wind in the store) and `sp`, 6-hourly instantaneous, DJF 2009/10–2013/14 (1,804 steps). Chunks span the globe, so ~19 GB is transferred for a small cropped cache. Chunks are read directly over HTTP and zstd-decoded from the array metadata, because the project pins `zarr<3` (`src/eurogrid/data/eerie.py`). SSP2-4.5 not loaded. |
| CMIP6 EC-Earth3 `historical` `r1i1p1f1`, table `day` | Pangeo CMIP6 on Google Cloud (`gs://cmip6`, Zarr v2) | Daily-mean `ua`, `va` at 1000 hPa, DJF 2009/10–2013/14 (451 days). 3.4 GB transferred, 33 MB cached. CF calendars (standard, noleap, 360-day) are decoded without `cftime`, and 0–360° longitudes are rolled to the contract (`src/eurogrid/data/cmip6.py`). |

Every loader returns the same canonical `(time, lat, lon)` dataset contract, which is checked in the offline test suite.

## Layout

```
config/settings.yaml      domain, periods, dataset ids, verified store facts, diagnostic parameters
src/eurogrid/contract.py  canonical (time, lat, lon) dataset contract every loader must satisfy
src/eurogrid/data/        loaders: smard, era5, eerie, cmip6   (phases 01, 02, 06)
src/eurogrid/diagnostics/ blocking, dunkelflaute               (phase 04; ramp rates not written)
src/eurogrid/models/      wind -> generation transfer          (phase 03)
src/eurogrid/biasadjust.py empirical quantile mapping (fit / apply, no I/O)
src/eurogrid/resample.py  daily-mean wind components, area-weighted grid coarsening
src/eurogrid/plotting.py  shared figure style, map and caption helpers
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
| 04 | TM1990 blocking (5-winter ERA5, `notebooks/03_blocking.ipynb`), Dunkelflaute (`notebooks/04_dunkelflaute.ipynb`); ramp rates and aliasing not done | blocking frequency vs longitude compared to published climatology |
| 05 | thin dashboard — not done | builds headless |
| 06 | EERIE historical evaluation — partly done: EERIE historical wind loader and wind-drought evaluation (`notebooks/05_eerie_bias_adjustment.ipynb`); one CMIP6 model (EC-Earth3) and sensitivity to output grid spacing (`notebooks/06_cmip6_and_resolution.ipynb`); EERIE blocking not done | model-vs-reanalysis figure, below-ground fraction reported |
| 06b | bias adjustment — done for EERIE 1000 hPa wind: monthly per-cell empirical quantile mapping to ERA5 100 m, split-sample (`src/eurogrid/biasadjust.py`) | evaluated only on winters not used in the fit |
| 07 | SSP2-4.5 projection (gated on 06) — not done | historical bias attached to every future statistic |

## Development

```
conda env create -f environment.yml && conda activate eurogrid
pytest          # network disabled
ruff check . && ruff format --check .
```

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: see *Data sources and access*; third-party data keep their own terms.
