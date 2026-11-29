# CV lines

Personal project, not peer-reviewed. Adjust the status wording if the repository changes.

## Project entry

**EuroGrid Climate Dynamics, independent research and software project | 2026–present**

A reproducible Python workflow that relates winter Euro-Atlantic blocking to low-wind and low-solar
periods in Germany, using ERA5 and SMARD as the reference before evaluating climate-model output.

- Built data workflows for ERA5 reanalysis and SMARD grid-operator data: validation, harmonisation to one
  dataset contract, caching and quality checks.
- Developed and tested diagnostics for atmospheric blocking (TM1990), renewable-energy droughts and the
  wind-to-generation step, and checked the generation proxy against observed German grid data.
- Ran the same wind-drought diagnostics on EERIE IFS-FESOM2-SR historical output (0.25° regridded,
  1000 hPa wind as a 100 m proxy) and one CMIP6 model (EC-Earth3), with a split-sample quantile-mapping
  test and the below-ground and grid-spacing limitations reported alongside the results.
- Wrote a modular Python package with offline tests and continuous integration.
- Not yet done: EERIE blocking, ramp rates and any future-scenario analysis.

**Technologies:** Python, Xarray, Dask, NumPy, Polars, Zarr, ERA5, EERIE, CMIP6, SMARD, Git, pytest.

## Result lines

Numbers come from the executed
`notebooks/05_eerie_bias_adjustment.ipynb` and `notebooks/06_cmip6_and_resolution.ipynb`
(DJF 2009/10–2013/14, wind only).

- Wrote a direct HTTP reader for the DKRZ EERIE Zarr v3 store and evaluated EERIE IFS-FESOM2 historical
  1000 hPa wind (0.25° regridded output, 6-hourly instantaneous, used as a 100 m hub-height proxy) against
  ERA5 for German winter wind droughts over five winters (DJF 2009/10–2013/14).
- Offshore, raw EERIE wind capacity factors were close to ERA5 (mean 0.61 vs 0.58 North Sea, 0.45 vs 0.45
  Baltic); onshore, where the 1000 hPa level lies below ground in 62% of cell-time steps, they were lower
  (0.21 vs 0.29), which mixes model bias with below-ground extrapolation.
- Monthly per-cell empirical quantile mapping matched ERA5 in the three fit winters (mean national wind CF
  0.35 vs 0.35) but overshot in the two held-out winters (0.38 vs 0.29), showing that a few winters of a
  free-running model cannot separate model bias from year-to-year variability; persistence and event timing
  are not changed by the mapping.
- In the two held-out winters, wind-drought events (national wind CF < 0.1 for ≥ 48 h) per winter were 3.5
  for ERA5, 3.0 for raw EERIE and 0.5 for adjusted EERIE: the mapping removed most events instead of matching
  ERA5.
- Added one CMIP6 model (EC-Earth3 r1i1p1f1, daily 1000 hPa wind, ~0.7°) to the raw comparison. With all three
  built from daily-mean wind components (which alone lowered ERA5's mean national wind CF from 0.33 to 0.28),
  mean CF was 0.28 (ERA5), 0.22 (EERIE) and 0.25 (EC-Earth3), and wind-drought events per winter were 5.0, 6.4
  and 5.4; one member each over five winters, so no significance claim.
- Block-averaging ERA5 and EERIE winds from 0.25° to 1° lowered mean national wind CF by 0.03 in both and added
  0.8 (ERA5) and 0.6 (EERIE) drought events per winter: a sensitivity of the same fields to output grid
  spacing, not a test of model resolution.
