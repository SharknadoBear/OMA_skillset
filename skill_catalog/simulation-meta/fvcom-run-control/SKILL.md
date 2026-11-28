---
name: fvcom-run-control
description: Initialize immutable FVCOM simulation projects, derive conservative time-step and sponge controls, generate site-selected Slurm attempts, audit TADA/final-time/output evidence, and maintain live HTML status. Supports Kestrel workflows and the Perlmutter Columbia combined smoke.
---

# FVCOM Run Control

After a regional ocean attempt, run `scripts/ocean_outputs.py --attempt ATTEMPT --accounting sacct.psv --history GRID_FILES --station STATION_FILES --restart RESTART_FILES --output AUDIT`. Use the completed parent and model-step accounting. It checks station and grid sampling against the initial checkpoint, verifies the scheduled restarts and native state variables, and writes a verified terminal-restart receipt for benchmark comparison or continuation.

Initialize a generic `baroclinic-temperature-salinity-tide-wind` study with the case's own grid, region, dates and site. Use `main_hawaiian_islands_month` for the 2025 September Hawaiian benchmark. For the supported Perlmutter CPU route, prepare `inputs.json` with a `files` map from every active native basename to its exact SHA-256 and immutable absolute scratch `path`. Run `python scripts/fvcom_run_control.py ocean-attempt --project PROJECT --case-name CASE --stage reader --binding FREEZE.json --inputs inputs.json --namelist CASE_run.nml --qos debug --nodes 1 --ranks 128 --walltime 00:30:00`. Transfer the resulting attempt directory and submit its exact script via the site skill. The job creates hardlinks and verifies every hash before launch. Use `--label` for individual benchmark repetitions and spin-ups. After terminal accounting, run `scripts/ocean_ledger.py` for the executed volume, heat and salinity terms. [Sources and ledger columns](../fvcom-build/references/saline_ocean.md)

Run `lake-audit` on scratch with `--attempt`, `--submission`, `--accounting` (headered `sacct -P` allocation and application rows), `--geometry` (frozen mesh manifest), `--river` (signed edge manifest), `--case-name`, `--cas` (study-owned restart object directory) and `--output`. The audit uses the frozen namelist, the real startup's time origin, sigma dimensions and station file to check every requested history, station and restart record. It compares zero-time fields against the actual startup, checks wet tributaries/outlet donors and 3D state, and replays all seven native surface diagnostics against their time-aligned inputs at each post-initial history record. The initial flux diagnostics precede the first physics step. Use `--checkpoint july1_restart=2025-07-01T00:00:00Z` for an additional verified single-record checkpoint. Each restart receipt binds the source job, UTC, native path and SHA-256 of the hardlinked object. Use a separate CPU analysis allocation for multi-day output.

For `baroclinic-temperature-wind-river` with profile `lake_superior_summer`, use `init` to resolve the NOAA lake grid and write the UTC stage plan. Use `join --project PROJECT` with the grid, forcing/initialization and configuration/build manifests. Use `lake-attempt` to freeze the stage-specific native namelist, exact filename-to-SHA-256 input map and frozen Perlmutter binary binding. The generated CPU launch verifies the staged files and executable before MPI starts. The production layout comes from the benchmark summary. [Lake workflow](../fvcom-simulation/references/lake_superior_baroclinic.md)

The lake schedule binds a freshwater phase-screening policy and its pressure-dependent equilibrium table in `analysis/thermal_screen`. Re-running `init` on a study with the earlier lake schedule writes `stage_plan_thermal_screen.json` for new scientific reductions and preserves the original stage schedule and its hash. Use the bound schedule to screen every wet layer before selecting the spin-up restart. [Freshwater screening and selection](../fvcom-simulation/references/lake_physics.md)

For `columbia_river_pair`, create each member with `init` and use the [matched-pair workflow](../fvcom-simulation/references/barotropic_tide_river.md). For each prepared single-stage attempt, run `python scripts/freeze_attempt_inputs.py --project PROJECT --attempt run/fresh_reproduction/attempts/ATTEMPT` before transfer. It binds the actual run namelist, station mapping, executable and flat file inventory in `input_freeze.json`. Repeating the command verifies the existing freeze.

For `columbia_wind_pair`, initialize the tide control and wind treatment with the retained grid branch `retained_columbia`. The [wind workflow](../fvcom-simulation/references/barotropic_tide_wind.md) defines the 14-day spin-up, cold-start stages and forcing checks. Use the same attempt and freeze commands with that grid branch.

Use this skill for local orchestration artifacts and evidence. Use `$kestrel-hpc` for the default Kestrel route, or `$perlmutter-hpc` when the request selects `execution.site: perlmutter`. The [Perlmutter pilot](../fvcom-simulation/references/perlmutter_columbia_pilot.md) documents the smoke-only profile, native executable binding, runtime checksums, and generated CPU debug submission.


## paper_barotropic

Use [the parent profile](../fvcom-simulation/references/paper_barotropic.md) for
paper requests. `init` resolves its settings and initializes only the fresh grid.
Derive aligned controls normally, then use `attempt --paper-stage smoke|production
--index 0|1|2 --controls controls.json --base-namelist stage.nml` plus the usual
input, project and resource arguments. Do not supply `--plan`, `--revision` or
the three-stage bundle. Each stage has three total submitted attempts, not three
retries. Do not resubmit an existing attempt. Use debug/shared for smoke;
production is two exclusive nodes/208 ranks with 104 ranks per node and core
binding. `--partition auto` omits the Slurm partition directive. Record each
job identity and terminal evidence in native trial artifacts. Corrections must
preserve the scientific request and cumulative counts. Production audit counts
default to the actual namelist duration/cadence (4,081/137 for this profile).

## Workflow

1. Initialize the fixed project from a `simulation_request_v1` JSON document:

```powershell
python scripts/fvcom_run_control.py init --request request.json --project PROJECT
```

For new `barotropic_tide` projects, initialization creates `agents/00_lead/`, `agents/01_grid/`, `agents/02_tpxo/`, and `agents/03_configuration_build/`, and records the mapping under `agent_layout` in the project manifest. Follow `$fvcom-simulation`'s `references/barotropic_agent_layout.md` for role ownership and handoffs. The scientific product paths remain unchanged. Benchmark-only projects do not acquire this layout; existing project manifests and evidence are preserved on reinitialization.

2. Derive the baseline controls from the exact metric 2DM and its ordered OBC chains:

```powershell
python scripts/fvcom_run_control.py controls --mesh fvcom_grid.2dm --source-crs EPSG:4326 --metric-crs EPSG:32615 --output controls.json
```

The external step uses `0.5 * minimum_element_altitude / sqrt(g * local_max_depth)` and is rounded downward to 0.1 seconds. Supply source and metric CRS together when the delivered 2DM serializes lon/lat even though FVCOM DAT files are projected. `ISPLIT` keeps the internal step within ten external steps and the conservative `0.5 * altitude / 2 m/s` advective limit. Each OBC radius is three times its median boundary-edge length; the baseline coefficient is 0.0025.

When a delivered grid contract is available, pass `--grid-contract grid_delivery_contract.json` to `controls`. It verifies the mesh hash and exact nodestring identity/order/hash, preserves declared cyclicity, and includes a cyclic chain's last-to-first edge exactly once in the sponge median. SMS nodestrings alone do not declare cyclicity; ordinary noncyclic chains remain open, and cyclic contracts must list unique nodes without repeating the first node at the end.

Pass `--time-quantum-seconds 360` for the April six-minute-output experiment. FVCOM advances fixed internal steps and requires output/restart intervals to be exact step multiples. The helper lowers the external step to the largest 0.1-second value whose internal step divides this common time quantum; if necessary it first lowers ISPLIT until a solution exists. It records the original CFL-derived proposal and never raises either control. The stability plan preserves this alignment and deduplicates actual controls. For other schedules supply their common time quantum. The namelist stage gate independently rejects incompatible durations and cadences. Columbia's 1.3 s / ISPLIT 4 proposal fails this gate; 1.2 s / 4 passes without relaxing CFL.

Append every material local or Kestrel operation to the non-secret provenance ledger. Never place a password or OTP in this command:

```powershell
python scripts/fvcom_run_control.py record --project PROJECT --kind preprocessing --command "fvcom_2dm_to_dat.py ..." --artifact input/base/preconfiguration_manifest.json
```

At the preparation barrier, validate exactly three role manifests through their common typed envelope (role-specific schema names are allowed):

```powershell
python scripts/fvcom_run_control.py join --manifest PROJECT/agents/01_grid/role_manifest.json --manifest PROJECT/agents/02_tpxo/role_manifest.json --manifest PROJECT/agents/03_configuration_build/role_manifest.json --output PROJECT/agents/00_lead/preparation_join.json
```

Use those paths for new barotropic projects. Existing projects may pass their recorded legacy manifest paths; the join command still validates the same common envelope. The status report discovers both fixed role handoffs and legacy worker manifests.

3. Create the finite, deduplicated stability strategy:

```powershell
python scripts/fvcom_run_control.py plan --controls controls.json --output stability_plan.json
```

Attempt zero is the baseline. The ordered single-axis retries precede the complete cross-product. Only external step, `ISPLIT`, sponge radius, and sponge coefficient may change.

4. Materialize a new attempt without overwriting evidence:

```powershell
python scripts/fvcom_run_control.py attempt --project PROJECT --grid-case accepted_t6v6 --plan stability_plan.json --index 0 --base-input INPUT_BASE --stage-namelist smoke=smoke_run.nml --stage-namelist canary=canary_run.nml --stage-namelist spinup=spinup_run.nml --module intel/2023.2.0 --module intel-oneapi-mpi/2021.11.0-intel --module netcdf-c/4.9.2-cray-mpich-intel --module netcdf-fortran/4.6.1-intel --remote-executable /scratch/path/fvcom --account hindcastra --partition standard
```

For stability work, supply exactly the smoke, canary, and spin-up namelists. The command creates ordered stage subdirectories so the same numerical controls advance only after the prior gate passes. A single `--base-namelist` remains available for non-staged runs.

The attempt command rewrites `INPUT_DIR` to the immutable attempt copy and `OUTPUT_DIR` to each stage run directory. Verify both bindings in `attempt_manifest.json`; otherwise a sponge override could be recorded without being consumed by FVCOM.

Before submission, verify runtime write permissions as well as input hashes. FVCOM 4.3.1 `CHECK_IO_DIRS` opens and rewrites `INPUT_DIR/.fvcomtestfile`; making an existing marker read-only can terminate initialization with Fortran error 47. Preserve the scientific file hashes and read-only modes, but leave this regular runtime marker owner-writable. If absent, create it before removing directory write permission. Reject a marker symlink or directory, retain the frozen source's OPEN/WRITE/CLOSE evidence, and verify the staged permissions. The output directory must also be writable. This exception does not permit scientific input changes.

Always pass the frozen executable's recorded module-load request. The generated Slurm scripts purge the inherited environment, load that stack, and print the effective module list before `srun`. If a pre-submission audit invalidates an already-materialized attempt without running it, preserve that package and create a deterministic `--revision 1` (then 2, and so on) of the same strategy index; never silently overwrite it.

For production selected from a benchmark, preserve the measured launch layout as well as ranks, nodes and modules. Use `--cpu-bind cores --exclusive` when the selected benchmark used explicit core binding and exclusive nodes. Verify `execution_layout` in the attempt manifest and the generated Slurm script before submission; an unspecified scheduler default is not evidence of matching the measured binding.

5. After `$kestrel-hpc` retrieves logs and products, audit the attempt and refresh the report:

```powershell
python scripts/fvcom_run_control.py audit --stdout stdout.log --stderr stderr.log --expected-final 2025-04-01T00:00:00Z --netcdf output.nc --restart restart.nc --exit-code 0 --output status.json
python scripts/fvcom_run_control.py report --project PROJECT
```

The root report includes preparation manifests, observation preflight, stability attempts, benchmark submissions, and terminal benchmark records. Refresh it immediately after every stability or benchmark attempt is prepared, submitted, retried, or audited.

Stable requires exit code zero, `TADA!`, expected final timestamp evidence, and readable required NetCDF/restart files. Blowup text, fatal input, timeout, NaN, corrupt output, premature time, or missing TADA fails. Keep one stability job active at a time. Never edit the frozen executable or use validation skill scores to choose an attempt.

## Production Output Gate

Use `scripts/audit_fvcom_production.py` in the scientific NumPy/NetCDF4 environment before declaring monthly production complete. Supply logs, exit code, exact namelist/mapping, every station and full-grid stack, final restart, and `--lineage input_freeze.json`. For relocated inputs supply `--startup-restart-netcdf` pointing to the actual frozen startup restart. The `fvcom_input_freeze_v1` file map must include its SHA-256, mapping hash and run namelist hash.

Require 7,201 station and 241 full-grid records for the April endpoint-inclusive experiment, at exact 360/10,800-second cadences. The shared `fvcom_time_anchor.py` reads the startup record's IINT at START_DATE; it never assigns an arbitrary first output record to that date. Full-grid and restart Times, Itime and Itime2 must agree independently. Float32 MJD is checked at its actual precision. Equal stack-boundary duplicates are permitted; shifted, conflicting, missing, masked or nonfinite records fail.

Native station output must retain its `time(time)` variable even when exact character/integer clocks are absent. Use `check_station_clock(dataset, externally_anchored_dates)` for a separate station-clock certificate; IINT alone is insufficient. This checks finite, unmasked native time, days-since units, shape and agreement within floating-point precision, plus every exact clock present. It complements the independent startup/IINT, cadence, endpoint and input-identity gates.

The audit checks flag-enabled full-grid/station variables, all present known physical state fields, and the frozen 3-D restart's velocity, vertical velocity (`ww`/`omega`), temperature/salinity and non-GOTM turbulence state. Restart state also requires `et`, `rho1`, `rmean1`, `tmean1`, `smean1`, `cor` and `cc_sponge` regardless of inactive tracers or optional output flags. Explicit `OBC_ON` enables required `obc_nodes`/`obc_type`; explicit `WETTING_DRYING_ON` requires the five native FVCOM 4.3.1 masks: `wet_nodes`, `wet_cells`, `wet_nodes_prev_int`, `wet_cells_prev_int` and `wet_cells_prev_ext`. All required state must have native, nonempty dimensions and finite unmasked values, including static mean fields without a time dimension. The upstream 4.3.1 writer does not produce `inundation_cells`; its absence is valid. If present as an extension, check it for finite unmasked values without requiring binary values. Case-stage adapters can invoke `restart_state_audit(paths, parsed_namelist)` directly; it complements rather than replaces their clock, grid and input-identity checks. Optional station/full-grid fields may be absent when their flags are false. The final restart must end at the exact requested time and IINT. A passing report records rule version `startup_anchor_exact_clock_3d_v1` and the externally verified time anchor for tidal validation.

The wet/dry field contract follows `WET_DRY_FILE_OBJECT` in [FVCOM 4.3.1 mod_ncdio.F](https://github.com/FVCOM-GitHub/FVCOM/blob/e2a265ca0c3f8a514a026906afec35c428c8d8a7/src/mod_ncdio.F) and its matching reader in `mod_startup.F`. Do not patch a model writer to supply an audit field absent from that source version.

## Terminal Rules

Stop for `user_stopped` or after every planned attempt has terminal evidence and none is stable. The latter is `scope_exhausted` only when the report identifies why a grid, forcing formulation, or source change is outside the authorized stability controls.

## Validation

For a Lake Superior freshwater COARE26Z reader or matched 24/48-hour window, use the opt-in `lake-attempt` binding, then `lake-coare-audit` on the closed allocation. The audit emits the native certificate for the hourly heat and water reducer. [Commands and archived cold-window replay](references/lake_coare_run.md)

```powershell
python scripts/selftest_project_layout.py
python scripts/selftest_fvcom_run_control.py
python scripts/selftest_lake_coare.py
python scripts/selftest_audit_fvcom_production.py
python scripts/selftest_fvcom_time_anchor.py
python -m compileall scripts
python C:\Users\huan111\.codex\skills\.system\skill-creator\scripts\quick_validate.py .
```

## Matched wind and discharge study

For `columbia_wind_river_factorial`, initialize each new member with the retained grid branch, the `fvcom-build` reuse binding and a common installed-skill receipt. Both the 24-hour smoke and the 28-day cold production start March 18. The river-only member uses a constant 101325 Pa atmosphere. The combined member validates the wind bundle and dynamic boundary alongside the river discharge. Freeze each attempt before transfer.

## Columbia baroclinic estuary salinity

Initialize the scenario `baroclinic-salinity-tide-wind-river` using profile `columbia_baroclinic_salinity_pilot`, a named case, `execution.site=perlmutter`, a resolved `perlmutter.project_dir` and a CPU account. The dated pilot covers March 18–19, 2025 on one CPU node with 52 MPI ranks, nine sigma layers and a 1.2-second step. Each independently materialized attempt gets a distinct identity. Supply the validated flat runtime inputs, producer manifest for the ocean salinity, the frozen native derivative from FVCOM Build and namelists from FVCOM Namelist Configuration.

```shell
python scripts/fvcom_run_control.py init --request request.json --project study
python scripts/fvcom_run_control.py salinity-attempt --project study --stage reader --build evidence/freeze.json --inputs inputs --ocean-manifest ocean/ocean_ts_manifest.json --namelist reader/columbia_run.nml
```

Transfer the generated attempt and identical flat inputs under its `input/` directory, verify its inventory and submit its `run.sbatch` through Perlmutter HPC. Collect the original `slurm.json`, `launch_identity.json`, stdout/stderr, all native NetCDF files and 52 rank files each for stage and boundary ledgers. Record the charged parent with `sacct -nP -j JOB -o JobIDRaw,State,ExitCode,Elapsed` as `accounting.psv`. Create `native_files.sha256` using `sha256sum accounting.psv launch_identity.json stdout.log stderr.log columbia*.nc salt_*_rank_*.dat` in the closed attempt. The audit reads native integer clocks, cell wetness, every layer of temperature and salinity, actual inflowing salinity, tide, station indexing and restart equivalence.

```shell
python scripts/fvcom_run_control.py salinity-audit --attempt reader_attempt --inputs inputs --output reader_attempt/native_audit.json
python scripts/fvcom_run_control.py salinity-attempt --project study --stage smoke --build evidence/freeze.json --inputs inputs --ocean-manifest ocean/ocean_ts_manifest.json --namelist smoke/columbia_run.nml --reader reader_attempt/native_audit.json
```

Wet negative salinity is reported with its actual volume, sigma level and node even when all numerical and reader checks pass. An optional `bottom-sensitivity` stage tests the native sloping-bottom tracer term over the same 12-minute reader interval and has its own audit.

For a matched one-day sensitivity, render and freeze `bottom-sensitivity-day`. Pass the successful `bottom-sensitivity` native audit with `--reader`. Each daily case requires its corresponding reader, forcing inventory and executable. Compare both cases over the same observational and physical acceptance criteria.
