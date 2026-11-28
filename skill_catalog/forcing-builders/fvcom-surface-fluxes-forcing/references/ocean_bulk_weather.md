# ERA5 surface exchange for a spherical ocean

The spherical FVCOM WRF reader requires nonnegative longitudes. The adapter writes a continuous 0–360° east longitude axis and verifies the serialized grid for each package. Keep fields in their original column order. A regional grid crossing the 0° seam requires a separately verified coordinate treatment.

Use `scripts/era5_ocean_bulk.py` with verified `era5-fetcher` caches. For the weather request select `ocean_bulk_weather`, `wind_10m` and `mean_sea_level_pressure`. For the static mask take a `land_sea_mask` snapshot on the same grid. Include the interval ending at model start and the interval ending one hour after model end. Supply the model endpoints as UTC hours.

```sh
python scripts/era5_ocean_bulk.py --era5 weather_cache --mask mask_cache \
  --start 2025-08-18T00:00:00Z --end 2025-08-19T00:00:00Z \
  --case hawaii --output smoke_surface
```

The four structured FVCOM files have separate identities. `_wnd.nc` supplies east/north winds in m/s. `_aip.nc` supplies mean sea-level pressure in Pa. `_hfx.nc` supplies 2 m temperature, relative humidity and local air pressure together with downwelling solar and thermal irradiance. `_emp.nc` supplies raw rain and a zero offline evaporation field. This last file requires a native saline coupling that derives signed vapor from its own latent heat. Run an evaporation and rain-dilution test on the production executable.

If ocean nesting needs an atmospheric pressure record before and after this runtime interval, request both guard hours from ERA5 and run `scripts/era5_ocean_pressure_guard.py --era5 weather_cache --runtime smoke_surface --case hawaii --output guard`. Its receipt verifies equality of the common pressure samples, coordinates and integer UTC clocks against the runtime package.

The writer reconstructs hourly end-anchored interval accumulations with linear transitions at minutes 0, 1, 59 and 60 and checks their integrals after NetCDF serialization. Moisture uses the COARE26Z air saturation function at the ERA5 dewpoint and temperature. The sea-surface albedo belongs to the model. The writer selects open-ocean ERA5 values for the bulk fields using the land fraction, records every donor replacement and retains original winds, rainfall and MSLP. Inspect coastal atmospheric gradients, the mask and the maximum donor distance for the study. The regional open-ocean method assumes connected marine water. Native structured interpolation and the offshore pressure slice must agree in the actual run.

The default `--rain-support native` preserves ERA5 rainfall at its weather-grid coordinates. For a coastal precipitation sensitivity, `--rain-support marine` uses the existing ocean donor for rainfall where the native land fraction exceeds 0.05. Compare both rain totals against independent coastal gauges on their reporting clocks and a spatial precipitation product across the affected wet area. Record donor distances and freshwater-volume changes. Run the chosen rain through a paired native model and restart check before adopting it for the scored interval.
