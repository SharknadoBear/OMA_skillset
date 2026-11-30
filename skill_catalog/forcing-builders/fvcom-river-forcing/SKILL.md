---
name: fvcom-river-forcing
description: Build and verify USGS or GloFAS node-distributed barotropic FVCOM river forcing, analytical Delaware P0-P7 river scenarios, FVCOM river NetCDF/NML, and optional sediment or microplastic inputs.
---

# FVCOM River Forcing

Use the USGS or GloFAS discharge workflow for `barotropic-tide-river`. The Delaware
helpers below also support analytical and tracer studies.

## Signed freshwater edges in a baroclinic lake

Use `scripts/build_lake_edge_rivers.py --series GAUGES.csv --control NOS_RIVER.ctl --source-grid DATED_FIELDS.nc --grid-manifest GRID_MANIFEST.json --prefix PREFIX --out NEW_DIR`.
Supply one row per station and time, with `timestamp_utc,gauge_id,discharge_m3s,temperature_degC,temperature_source`.
Preserve station IDs as strings, including leading zeroes. Represent each gauge
with a positive magnitude and let the operational control assign signed
fractions to native shoreline elements. Record any temperature climatology
and retain measured and applied volume separately. Set the native location
to `edge` and use a reader that applies prescribed temperature to incoming
water and local layer temperature to withdrawals. The outlet file carries a
finite zero placeholder. The ready manifest records the source hashes, native
face endpoints, per-gauge volumes, distribution factors and all three clocks.

## GloFAS river inflow

For ordinary river-enabled barotropic studies, use `glofas-data-fetcher` to retrieve consolidated v4 LISFLOOD historical `dis24` for the catchment and interval. Inventory and extract the NetCDF members. The last requested flow day requires the following midnight's valid time. Include neighboring days when available. Identify an exact cell on the contributing river from routing or catchment evidence; record outlet distance, intervening tributaries and drainage-area mismatch. Regional averages do not represent a river discharge.

```sh
python scripts/glofas_discharge.py --netcdf discharge.nc --reach-id upstream-cutoff --latitude 59.025 --longitude -135.525 --reach-evidence "See the reviewed reach and catchment map in reach.json" --output source_manifest.json
```

Replace the example cell with the reviewed coordinates. Supply the same `reach_id` and `source_to_cutoff_km` in the grid mapping. Run the same builder and stage audit as below using that source manifest. The writer reads one cell, verifies source hashes, and preserves each preceding UTC day's volume. Linear one-hour transitions between daily values are reconstruction conventions. Disclose the absence of measured subdaily variation. The two fixed Columbia comparisons prescribe their original USGS gauge.

## Observed barotropic inflow

1. Obtain a complete, regular `usgs_continuous_discharge_v1` source through
   `usgs-rivers`. Document the gauge and its hydrologic relationship to the
   upstream cutoff. Supply nonnegative, tidally filtered volume inflow for the
   Columbia estuary.
2. Use the final mesh and ocean OBC from preconfiguration. The grid specialist
   supplies a reviewed cutoff mapping with `mesh_sha256` (metric `_grd.dat`),
   `obc_sha256` (`_obc.dat`), `cutoff_description`, `gauge_to_cutoff_km`,
   `wet_depth_floor_m` and ordered `nodes` containing `node_id` and physical
   tributary `width_m` along the cutoff. The builder derives each node's share
   from width times local runtime depth. The leading dimensions of the grid
   and depths must match. River nodes belong on the ocean-connected, wet solid
   boundary. Check realized wetness again during model execution.
3. Invoke the builder using the simulation interval. Source padding accommodates
   interpolation. The model applies the cold-start ramp.

```bash
python scripts/build_barotropic_river.py --source-manifest gauge/source_manifest.json --mapping river_cutoff.json --grd case_grd.dat --dep case_dep.dat --obc case_obc.dat --start 2025-03-29T00:00:00Z --end 2025-04-15T00:00:00Z --interval-seconds 360 --output-dir forcing/river_001
```

Pass `river_manifest.json` to namelist configuration as `bindings.river_manifest`.
The `fvcom_river_forcing_v1` manifest binds each runtime file, source, mesh,
ocean boundary, mapping and depths. It records per-node weights, peak discharge
rounding error and independent comparisons of written and source water volumes.
The node-based variable inflow uses the native character `'uniform'` vertical
distribution. The reader requires `river_temp` and `river_salt`, populated
with 20 °C and 30 PSU for the uniform, inactive scalars in this scenario.

For an estuarine baroclinic salinity run with fixed temperature, pass
`--freshwater-temperature-startup START.nc` to the same builder. It writes
zero practical salinity at every receiving node and time, and the reader's
temperature companion uses each receiver's sigma-thickness-weighted startup
profile. The single startup record must match the first river clock and mesh
bathymetry. Its SHA-256 and temperature values are recorded in the manifest.
Use calculated river tracer transport with this input. Positive freshwater
adds volume and zero salt. Verify native receiver wetness and incoming
discharge throughout the run.

## Core Rules

- Reuse the bundled scripts; write the least new code possible.
- Treat the built-in P0-P7 Delaware cases as ready examples, not a universal river-forcing configuration.
- Keep river/inflow nodes separate from ocean OBC nodes generated by `fvcom-preconfiguration`.
- Preserve positive discharge units and FVCOM time conversion conventions from the scripts.
- Use the copied `microplastic_forcing.py` only for tracer concentration coupling; do not duplicate microplastic formulas elsewhere.

## Bundled Scripts

- `scripts/analytical_river_forcing.py`: Delaware P0-P7 analytical river-forcing builder and CLI.
- `scripts/usgs_rivers_fetcher.py`: USGS NWIS discharge fetch/cache and flow helper functions.
- `scripts/microplastic_forcing.py`: copied microplastic concentration helper used by river forcing.
- `scripts/fvcom_writer.py`: FVCOM river NetCDF and NML writer helpers.
- `scripts/grid_utils.py`: FVCOM time and grid utility helpers.

## Typical Use

Generate selected default-registry cases:

```powershell
python scripts/analytical_river_forcing.py P0 P1 --plastic-source legacy_constant
```

Use `--plastic-source drbc_microfiber` only when the required DRBC workbook and FVCOM-MP plastic config files are available in the expected project layout or are passed through code-level helper calls.

For non-Delaware domains, use the script as a template/library: define the project river names, river nodes, gauge sources, node weights, and tracer scenario before writing FVCOM river files.

## Validation

For packaging checks only:

```powershell
python -m compileall scripts
python scripts/selftest_barotropic_river.py
python C:\Users\huan111\.codex\skills\.system\skill-creator\scripts\quick_validate.py .
```

For scientific use, validate gauge selection, node distribution, tracer values, river temperature/salinity, and FVCOM namelist integration before model execution.
