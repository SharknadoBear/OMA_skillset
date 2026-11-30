# `simulation_request_v1`

```yaml
schema: simulation_request_v1
mode: barotropic_tide | barotropic-tide-river | barotropic-tide-wind | barotropic-tide-wind-river | baroclinic-temperature-wind-river | baroclinic-salinity-tide-wind-river | baroclinic-temperature-salinity-tide-wind | benchmark
profile: paper_barotropic | columbia_river_pair | columbia_wind_pair | columbia_wind_river_factorial | columbia_baroclinic_salinity_pilot # optional, mode-specific
case_id: string
project_dir: optional absolute or workspace-relative path
grid_policy: accepted_then_fresh | fresh_only | retained_only
period:
  analysis_start: optional UTC timestamp
  analysis_end: optional UTC timestamp
  spinup_days: optional positive number
physics:
  formulation: three_dimensional_barotropic
  temperature_c: optional number
  salinity_psu: optional number
  sigma_levels: 10 # ten interfaces, nine layers; legacy sigma_layers also counts levels
river: # example for barotropic river modes; provider-specific alternative below
  provider: usgs
  station_id: "14246900"
  parameter_code: "72137"
tpxo:
  constituents: all_available
observations:
  provider: noaa_coops
  station_policy: all_available_inside_wet_domain
  water_level_mapping_policy: strict_inside  # or containing_cell_or_nearest_wet_cell
  current_policy: downward_all_bin_profiles_only
kestrel:
  source_dir: /home/yhuang168/FVCOM_source_agent_test
  account: hindcastra
  partition: auto
resume_from: optional state or attempt token
benchmark: # optional explicit override of the exploratory default
  ranks: [52, 104, 156, 208]
  probe_ranks: [312, 416]
  probe_simulated_hours: 1
  segment_simulated_hours: 24
  repeats: 1
  max_ranks: 416
  extend: false
  production_objective: fastest # or pareto_knee, least_node_hour
```

An ordinary `barotropic-tide-river` or `barotropic-tide-wind-river` request can instead specify `river: {provider: glofas, reach_id: RIVER_REACH, latitude: CELL_LAT, longitude: CELL_LON}`. Supply numeric cell-center coordinates. The river specialist binds the cell to an identified catchment and the grid worker's inflow cutoff. Named gauge-based experiments retain their prescribed gauges. When ancillary modeled fields are requested, name the NOAA system, purpose, variable, period and locations in the science request; follow the [source selection guide](noaa_model_sources.md).

Dates must be UTC and analysis end is exclusive. Defaults for an unspecified Galveston test are analysis `[2025-04-01T00:00:00Z, 2025-05-01T00:00:00Z)`, seven spin-up days, a forcing start of `2025-03-25T00:00:00Z`, and six-minute forcing/station cadence.

`fresh_only` starts from a new grid and initializes only `fresh_reproduction` scientific branches. It never imports accepted inputs. `accepted_then_fresh` retains the legacy two-case order. The manifest's `grid_order` is authoritative for stage iteration. `forcing/shared_source` means source shared by roles within this project, not between independent projects.

Default new projects to `Workspace/fvcom-simulation/<case_id>`. Explicit and historical roots remain valid. `physics.sigma_layers` is a legacy alias for the number of sigma levels; when both aliases are provided they must agree. Do not change the physical vertical grid during a terminology migration.

## Internal project layout

`execution.site` defaults to `kestrel`. For the [Perlmutter Columbia pilot](perlmutter_columbia_pilot.md), set `execution.site: perlmutter`, use a `perlmutter` object in place of `kestrel`, and select only the smoke stage. The object accepts `account`, `project_dir`, `source_dir`, `build_environment`, the pinned `source_repository` and `source_commit`, and the pilot scheduler settings `constraint: cpu`, `qos: debug`, `nodes: 1`, `ranks: 52`, `threads_per_rank: 1`, `walltime: "00:30:00"`.

For new `barotropic_tide` projects, the [fixed agent workspace contract](barotropic_agent_layout.md) adds the following role roots; `benchmark` projects do not require them:

```text
<project>/agents/00_lead/
<project>/agents/01_grid/
<project>/agents/02_tpxo/
<project>/agents/03_configuration_build/
```

The scientific product layout remains:

```text
<project>/
  gridding/accepted_t6v6/
  gridding/fresh_reproduction/
  forcing/shared_source/
  forcing/accepted_t6v6/
  forcing/fresh_reproduction/
  input/<grid_case>/base/
  input/<grid_case>/attempts/attempt_NNNN/
  input/<grid_case>/final/
  run/build/
  run/<grid_case>/attempts/attempt_NNNN/
  run/<grid_case>/benchmark/
  output/<grid_case>/station/
  output/<grid_case>/condensed/
  analysis/observations/
  analysis/<grid_case>/
  analysis/validation_report.html
  project_manifest.json
  project_status.json
  commands.jsonl
  report.html
```

Project and worker manifests contain relative artifact paths when inside the project, UTC timestamps, SHA-256 for immutable inputs/outputs, code and source lineage, warnings, blocking reasons, and resume tokens. They never contain credentials.

For a regional ocean with joint temperature, salinity and offshore currents, use the [regional ocean request and execution contract](regional_ocean_ts.md). The dated profile is `main_hawaiian_islands_month`.

## Columbia estuarine salinity profile

The estuarine salinity pilot uses its own explicit profile and a marine baroclinic formulation. A minimal private request for the [March salinity workflow](columbia_baroclinic_salinity.md) is shown below. Resolve the allocation and absolute scratch project directory for the selected site before use.

```yaml
schema: simulation_request_v1
case_id: columbia_baroclinic_salinity_20250318
mode: baroclinic-salinity-tide-wind-river
profile: columbia_baroclinic_salinity_pilot
execution: {site: perlmutter, stages: [reader, smoke]}
perlmutter: {account: example_cpu, project_dir: /scratch/example/columbia_salinity}
```

The profile resolves the nine layers, March 18–19 analysis period, native hotstart schedule and fixed-temperature active-salinity formulation. Preserve the selected temperature source and any fallbacks in the initialization manifest.

## Paired Columbia profile

The separate `columbia_river_pair` profile requires an explicit mode, either
`barotropic_tide` for the control or `barotropic-tide-river` for the treatment.
The two requests share one freshly generated grid and frozen executable. Use the
[river workflow](barotropic_tide_river.md) for forcing handoffs and pair validation.
Place `kestrel.project_dir` for each member directly beneath the common
`kestrel.pair_root`. Put the shared `kestrel.source_dir` under that pair root.
Set the verified native compiler, options and modules in `kestrel.build_environment`.
If the login or compute shell needs a site initialization file to expose those modules,
record its absolute path as `kestrel.build_environment.module_init`.

## Paper profile

`profile: paper_barotropic` selects the [paper workflow](paper_barotropic.md).
Run Control resolves the fixed dates, fresh-only grid, physics, stage limits and
production layout into `request.json` before initialization. Explicit conflicts
fail validation; omission of the profile preserves ordinary defaults. No version
suffix is part of the profile name. Record the installed skill commit separately.
Supply `kestrel.project_dir` for the assigned remote root and `source_dir` for its
project-owned source copy. After native environment discovery, record
`kestrel.build_environment` with `os`, `compiler`, `compiler_options`, `modules`
and an RH8 `fallback_reason` when applicable. Complete this preparation before
freezing the request. Authentication/discovery does not launch a model run.

The paper resolver also fixes `kestrel.source_repository` to
`https://github.com/SharknadoBear/FVCOM_MP.git` and `kestrel.source_commit` to
`f8e4b50d4fd51409febcefc763cbc5dca11870e2`. These identify the independently acquired
base source; record permitted build-portability diffs separately. Build finalization
checks the observed revision and its freeze binding. Keep plastic/sediment features
off; using the FVCOM_MP repository does not enable microplastic physics.

## Columbia wind pair

Set `profile: columbia_wind_pair` on both requests. Use `barotropic_tide` on the
control and `barotropic-tide-wind` on the treatment. The profile resolves
`retained_only` to the single grid branch `retained_columbia`. Freeze the
retained mesh with its earlier source-bound topology and ordered OBC evidence.
The [wind workflow](barotropic_tide_wind.md) defines pressure handling,
offshore reference, stage windows and the paired NOAA assessment.

## Columbia wind and river factorial

The `columbia_wind_river_factorial` profile accepts the four barotropic modes and fixes the retained Columbia mesh and March 18–April 15, 2025 UTC integration. Use the same Port Westward source in the two river-bearing members. The four-member validator accepts the verified tide and wind members of the earlier 28-day wind study. [Combined forcing and comparison](barotropic_tide_wind_river.md)
