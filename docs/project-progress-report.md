# EuroGrid-Climate-Dynamics: progress report

What has been built, what the notebooks show, what is established so far and
what is still open. Updated 29 November 2026. Independent personal project,
not peer-reviewed.

## 1. Goal

The project asks whether climate models reproduce the winter weather that
matters for the German power system: Euro-Atlantic blocking and periods of
low wind and solar output. The order of work is fixed:

1. ERA5 reanalysis as the meteorological reference.
2. SMARD grid-operator data as the generation reference.
3. Validate the wind-to-power step against SMARD.
4. Build and test blocking and renewable-drought diagnostics on ERA5 and SMARD.
5. Run the same diagnostics on historical model output and report the bias.
6. Only then look at future projections, always next to that historical bias.

Steps 1–4 are done. Step 5 is done for wind droughts but not for blocking.
Step 6 has not started.

The project does **not** claim that ocean coupling causes or controls blocking
persistence. That would need a coupled-vs-uncoupled experiment pair.

## 2. Status

| Part | Status | Notebook or code |
|---|---|---|
| Dataset contract, loaders, caching, offline tests, CI | done | `src/eurogrid/`, `tests/` |
| SMARD generation and installed capacity by TSO zone | done | `data/smard.py`, notebook 01 |
| ERA5 100 m wind, surface pressure, `ssrd`, Z500 | done | `data/era5.py`, notebook 01 |
| Wind-to-power transfer, validated against SMARD | done | notebook 02 |
| TM1990 blocking, five ERA5 winters | done | notebook 03 |
| Dunkelflaute (wind + solar), ERA5 vs SMARD, overlap with blocking | done | notebook 04 |
| EERIE historical wind droughts, raw and with quantile mapping | done | `data/eerie.py`, `biasadjust.py`, notebook 05 |
| One CMIP6 model (EC-Earth3) and 0.25° vs 1° grid-spacing sensitivity | done | `data/cmip6.py`, `resample.py`, notebook 06 |
| EERIE blocking | not done | |
| Ramp rates and 6-hourly sampling aliasing | not done | |
| Dashboard | not done | |
| SSP2-4.5 projection | not done | |

## 3. What each notebook shows

**01 Data.** What was downloaded from ERA5 and SMARD, the domain and fleet
boxes, coverage and quality checks. SMARD gives zone totals, not plant
locations, so the capacity maps use approximate zone positions.

**02 Wind to power.** ERA5 100 m wind through one generic power curve,
averaged over fleet boxes, against SMARD. Onshore correlation is 0.90–0.94
(January 2023). Adding a Baltic box raises 50Hertz offshore correlation to
0.79–0.83. Most capacity-factor biases are within ±0.06; TenneT offshore is
over-predicted (+0.18 in Nov–Dec 2024).

**03 Blocking.** The TM1990 index on daily Z500 over five DJF winters
(2020/21–2024/25), with a 20° sector test and a five-day persistence test.
Blocked days peak over the Atlantic–European sector, the same shape as
published climatologies but not the same amplitude. The persistent
blocked-day share ranges from 1.4% (2021–22) to 6.5% (2022–23).

**04 Dunkelflaute.** A capacity-weighted national index (solar, onshore,
North Sea and Baltic offshore, Dec 2024 SMARD weights). The daily ERA5 index
tracks SMARD with correlation 0.96–0.98. At capacity factor < 0.1 for ≥ 48 h
there are 30 ERA5 and 31 SMARD events, 28 of them matched. On days with a
persistent European block, 47% of days are below 0.1, against 26% of all
winter days.

**05 EERIE historical wind.** EERIE IFS-FESOM2-SR, 0.25° regridded output,
1000 hPa wind as a 100 m proxy, 6-hourly, DJF 2009/10–2013/14, wind only. The
1000 hPa level is below ground in 62% of onshore cell-time steps (North Sea
26%, Baltic 24%), so onshore differences mix model bias with extrapolation.
Offshore, raw EERIE is close to ERA5 (North Sea 0.61 vs 0.58, Baltic 0.45 vs
0.45). Monthly per-cell quantile mapping, fitted on three winters, matches
ERA5 in those winters but overshoots in the two held-out winters (mean
capacity factor 0.38 vs 0.29; drought events per winter 0.5 vs 3.5 for ERA5
and 3.0 for raw EERIE).

**06 CMIP6 and grid spacing.** EC-Earth3 `r1i1p1f1` daily 1000 hPa wind
(~0.7°) against EERIE and ERA5 over the same winters, all built from
daily-mean wind components. Mean national wind capacity factor is 0.28 (ERA5),
0.22 (EERIE) and 0.25 (EC-Earth3); drought events per winter are 5.0, 6.4 and
5.4. Using daily-mean components alone lowers ERA5's mean from 0.33 to 0.28.
Block-averaging ERA5 and EERIE from 0.25° to 1° lowers the mean by about 0.03
and adds 0.8 and 0.6 events per winter. This is sensitivity to output grid
spacing, not a test of model resolution.

## 4. What is established, and what is not

Established, within the limits above:

- the ERA5-based national index reproduces SMARD's daily variability and most
  of its drought events over five winters;
- the blocking detector runs consistently and gives the expected longitude
  shape;
- drought days in ERA5 coincide with a positive Z500 anomaly over the
  northern North Sea and a negative one to the south;
- the same wind-drought statistics can be computed on EERIE and EC-Earth3, and
  their differences from ERA5 are reported.

Not established:

- a multi-decadal blocking or drought climatology (five winters are a pilot);
- that blocking causes droughts (association only, no significance test);
- that any model is better than another, or any benefit of higher resolution
  (one member per model, five free-running winters, regridded output);
- an estimate of actual wind-farm generation from the 1000 hPa proxy (it is an
  indicative weather-resource calculation);
- whether EERIE reproduces blocking;
- any future change.

## 5. Data held locally

Not committed to Git; every cache is rebuilt by the loaders.

- ERA5: hourly 100 m wind, `sp`, `ssrd` and 6-hourly Z500 for DJF
  2020/21–2024/25; 6-hourly 100 m wind for DJF 2009/10–2013/14.
- SMARD: weekly generation and installed-capacity files as Parquet.
- EERIE: 1000 hPa `u`, `v` and `sp`, DJF 2009/10–2013/14 (about 19 GB
  transferred for a small cropped cache).
- CMIP6 EC-Earth3: daily 1000 hPa `ua`, `va`, DJF 2009/10–2013/14 (3.4 GB
  transferred, 33 MB cached).

Not available: EERIE Z500 and future-scenario output, plant-level MaStR
locations.

## 6. Checks

86 offline tests (network blocked), `ruff check`, `ruff format --check` and
CI on every push. Notebooks 01–06 run top to bottom with no errors, and the
key results in 05 and 06 are printed from computed values.

## 7. Next steps

1. EERIE blocking: load EERIE Z500 and run the TM1990 detector against ERA5
   over the same winters.
2. Ramp rates from hourly ERA5 and SMARD, and how much 6-hourly sampling
   misses.
3. If native-resolution EERIE output is used later, separate grid effects from
   model configuration, sampling frequency and ensemble size before reading
   any difference as a resolution effect.
4. A projection only after 1, with the historical bias attached.

## 8. Where to read it

- Repository: <https://github.com/TunaHim/EuroGrid-Climate-Dynamics>
- Notebooks (GitHub renders the outputs): <https://github.com/TunaHim/EuroGrid-Climate-Dynamics/tree/main/notebooks>
- Engineering overview: <https://tunahim.github.io/EuroGrid-Climate-Dynamics/engineering_overview.html>
- Source code: <https://github.com/TunaHim/EuroGrid-Climate-Dynamics/tree/main/src>
- Tests: <https://github.com/TunaHim/EuroGrid-Climate-Dynamics/tree/main/tests>

## 9. In one sentence

The ERA5/SMARD reference is built and validated, and the same wind-drought
diagnostics have been run on EERIE historical and one CMIP6 model; EERIE
blocking, ramp rates, the dashboard and any projection are still to do.
