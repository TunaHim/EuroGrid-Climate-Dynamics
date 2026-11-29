# CV lines

Personal project, not peer-reviewed. Numbers come from the executed
`notebooks/05_eerie_bias_adjustment.ipynb` (DJF 2009/10–2013/14, wind only).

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
