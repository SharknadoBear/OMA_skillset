---
name: fvcom-simulation
description: Orchestrate FVCOM barotropic experiments and baroclinic lake, estuary, and regional ocean runs, including joint temperature and salinity with three-dimensional ocean boundary currents and tides.
---

# FVCOM Simulation

The default execution site is Kestrel. An explicit `execution.site: perlmutter` selects `$perlmutter-hpc` for the [Columbia combined pilot](references/perlmutter_columbia_pilot.md), [estuarine salinity pilot](references/columbia_baroclinic_salinity.md), [baroclinic Lake Superior study](references/lake_superior_baroclinic.md) and [regional ocean temperature and salinity workflow](references/regional_ocean_ts.md).

Interpret the science request and route the complete workflow through the relevant specialist skills. Use the packaged lake validation CLI for the freshwater hindcast and operational-reference comparisons. Site access follows the selected HPC skill.

For freshwater baroclinic runs, use the [native heat and water budgets and spinup sensitivity CLI](references/lake_physics.md) to evaluate the common-period trials and document the selected restart.

When a prescribed HRRR heat flux drives wet Lake Superior water below its local freezing point, use the [freshwater COARE26Z diagnostic](references/lake_superior_baroclinic.md#freshwater-coare26z-diagnostic) to compare the same cold and warm windows with surface-temperature-dependent exchange. Keep the physically qualified restart and the longer experiment's choice of heat forcing explicit.

Read [simulation request contract](references/simulation_request_v1.md) before initializing a project and [state and manifest contract](references/state_contract.md) before resuming one.

For `barotropic_tide`, read the [fixed agent workspace contract](references/barotropic_agent_layout.md) before initialization or delegation. The caller supplies the project root; this skill owns the structure beneath `agents/`. Experiment matrix names belong outside the project, not in this contract.

For a regional model reference, select the matching [NOAA operational model connector](references/noaa_model_sources.md) and use `scripts/noaa_reference.py` to invoke its native workflow. Inventory the requested period and variables before selecting a reference or a compatible initialization source. Keep comparisons against observations separately identified.

For a general barotropic river request, select measured USGS discharge or modeled GloFAS v4 discharge for a reviewed river reach. Pass the source identity to the river writer and stage its verified NetCDF and namelist. See the [river workflow](references/barotropic_tide_river.md). The [configuration and skill inventory](references/configuration_inventory.md) lists the roles by task.

## paper_barotropic profile

For an explicit `paper_barotropic` request, use `mode: barotropic_tide` with
`profile: paper_barotropic` and read [the short paper workflow](references/paper_barotropic.md).
Use the **Three Initial Preparation Roles** and **Join and Preparation Gate** below
for common scientific preparation. The profile replaces all default dates,
grid order, subsequent stability/benchmark/production sequencing and retry policy.
Do not run the ordinary Initialize, Numerical Controls and Stability, or Benchmark,
Production, and Validation recipes for this profile. Its sole run stages are
24-hour smoke and 17-day cold-start production, each with three total attempts.
Keep native evidence only; Bear controls campaign timing and stopping.

## Continuity during remote waits (all profiles)

On Perlmutter, use `$perlmutter-hpc` to reconcile the existing submission receipt with native Slurm accounting. Record the study directory, allocation, job ID, stage and next dependent action locally. Continue monitoring the same job through completion. When the daily certificate expires, renew it through SSHProxy and resume from the recorded job ID.

### Kestrel

Before ending a turn while awaiting a submission result, remote build or transfer,
queued job, or running job, the simulation lead must follow `$kestrel-hpc`'s
**Mandatory follow-up for a remote wait** in `references/bridge-reliability.md`.
Workers return their wait identities to the lead; the lead owns one same-chat
heartbeat for this trial and reuses it across stages.

Keep a small trial-local wait record with original request/task/job receipts,
exact owned paths, the permitted next action, deadline and expected next check.
Create or update the heartbeat through the app interface before yielding; retain
its receipt. On wakeup, reconcile the original operation before continuing this
trial. A pending or uncertain submission never authorizes duplicate submission.
Stay quiet while unchanged; report authentication needs or an observation gap.
If scheduling fails or is unavailable, report that continuation is not established
and give the next manual check instead of claiming a scheduled wakeup.

Pause the heartbeat at completion, explicit inability, or a human pause/stop;
resume only when authorized. Wakeups do not launch another trial or alter human
timing, attempt counts or scientific gates. Do not create campaign controllers,
global hooks or polling daemons. This rule also applies to `paper_barotropic`.

## Modes (ordinary workflow)

- `baroclinic-temperature-salinity-tide-wind` (experimental) handles joint active temperature and salinity, 3-D ocean currents, tides and surface exchange. The `main_hawaiian_islands_month` profile defines the Hawaiʻi benchmark. The 24-hour pilot exposed localized restart differences. Verify whole-grid continuation before advancing to a monthly hindcast. [Regional ocean workflow](references/regional_ocean_ts.md)

- `baroclinic-salinity-tide-wind-river`: use the [estuarine salinity workflow](references/columbia_baroclinic_salinity.md) for a dated estuarine hotstart, fixed temperature, ocean and river salinity, and depth-resolved gauge and salt-intrusion comparisons.

- `baroclinic-temperature-wind-river`: use the [Lake Superior baroclinic workflow](references/lake_superior_baroclinic.md) for the native NOAA lake geometry, a dated three-dimensional initialization, freshwater surface and river budgets, spin-up sensitivity, Perlmutter benchmarking and a summer hindcast.

- `barotropic_tide`: prepare, stabilize, benchmark, run, and validate a tide-only FVCOM case.
- `barotropic-tide-river`: add observed or modeled river discharge to the three-dimensional barotropic tide workflow. Follow [river preparation and validation](references/barotropic_tide_river.md) for the source, mesh, configuration, and experiment-specific gates. The optional `columbia_river_pair` profile selects a matched control and treatment with a short cold-start schedule.
- `barotropic-tide-wind`: drive a three-dimensional barotropic case with tides, surface wind stress, absolute atmospheric pressure, offshore sea-level anomalies and open-boundary inverse-barometer response. Follow the [wind workflow](references/barotropic_tide_wind.md), including the matched Columbia profile.
- `barotropic-tide-wind-river`: combine the complete wind and ocean-boundary forcing with observed or GloFAS river inflow. The [combined workflow](references/barotropic_tide_wind_river.md) defines the four-member Columbia comparison.
- `benchmark`: use a verified restart and matching 24-hour segments to compare layouts on the selected site. Report speed, node-hours and field differences at the same model times.

Default new projects to `Workspace/fvcom-simulation/<case_id>` and their Kestrel mirror to `/scratch/yhuang168/FVCOM_Simulation/<case_id>`. Preserve explicit project roots and existing archives. Use the internal project layout in the request contract. Attempts are immutable; resume a complete stage or create the next numbered attempt.

## Initialize

1. Parse the prompt as `simulation_request_v1`. Preserve explicit dates, benchmark policy, and settings. For the April 2025 tide experiment use 2025-04-01 through 2025-05-01 UTC for analysis, seven spin-up days beginning 2025-03-25, 20 C, 30 PSU, ten uniform sigma levels (nine layers), all TPXO constituents, and the requested NOAA station mapping policy. An explicit `observations.water_level_mapping_policy` overrides the legacy inside-only station policy for water levels only.
2. Invoke `$fvcom-run-control` to initialize the project, provenance ledger, `project_status.json`, `commands.jsonl`, and `report.html`. For a new barotropic project it also creates the four fixed role folders and records their relative paths in `project_manifest.json`.
3. Use the selected site's authentication skill. For Perlmutter, inspect the daily certificate and use the official SSHProxy window for interactive renewal. For Kestrel, request secure Password+OTP entry in its credential window.
4. Honor the request's grid policy. With `fresh_only`, generate a new grid and do not inspect or import accepted mesh packages. Otherwise preserve, hash and freeze accepted inputs before creating project-owned copies or derivatives.

## Three Initial Preparation Roles

Prepare three independent roles and require each to return a typed role manifest satisfying the common worker envelope in the state contract. Use three concurrent workers when slots permit. When the simulation lead is itself a child agent with only two child slots available, it performs configuration/build and delegates grid and TPXO. Three complete role manifests remain mandatory regardless of thread count:

1. **Grid worker** invokes `$fvcom-grid-generation` for a fresh case, or verifies and freezes an accepted delivery. It later invokes `$fvcom-preconfiguration` after the join.
2. **TPXO worker** invokes `$tpxo9v5-data-fetcher` to inventory and stage a registered, padded, model-neutral harmonic product for tidal runs. In the regional ocean mode this is the forcing and initialization role. Acquire the ocean and atmospheric sources during grid preparation, then use the returned mesh and open-boundary numbering to build the native initial state, nesting and surface forcing.
3. **Configuration/build worker** invokes `$fvcom-namelist-configuration` for a provisional configuration and `$fvcom-build` for the source audit, compilation and reader checks through the selected HPC skill.

The simulation lead remains the sole coordinator. Do not create hidden workers or let roles overwrite one another's artifact roots. A campaign parent owns shared skill edits and installs; workers report defects and use the recorded installed version.

For barotropic projects, pass each role its assigned `agents/` workspace and canonical product ownership from the fixed workspace contract. Collect the three `role_manifest.json` handoffs there, including when the lead performs a role directly. The lead controls publication into shared runtime inputs; the role folders do not replace the scientific product layout.

## Join and Preparation Gate

Wait for all three manifests. Advance only when each is `ready`, hashes are present, resume tokens are unique, the executable is frozen, the grid delivery is benchmark-ready, and its `fvcom_tge_boundary_junction_gate.passed` value is true. After the build and grid workers join, invoke `$fvcom-grid-generation`'s `audit_fvcom_tge_topology.py` against the delivered 2DM and the exact frozen-tree `tge.F`; require both the reproduced cell-sum decision and source-pattern/SHA binding to pass. This second, source-bound join gate is mandatory even when an earlier algorithm-only grid audit passed. A registered-data or authentication requirement is `waiting_user`, not a scientific failure.

For each grid case in the initialized manifest's `grid_order` (`fresh_reproduction` only for `fresh_only`; otherwise `accepted_t6v6`, then `fresh_reproduction`):

1. Invoke `$fvcom-preconfiguration` with the complete grid-delivery contract and the passing source-bound TGE junction audit. Require metric `_grd.dat`, positive-down depth, per-node geodetic latitude in `_cor.dat`, exact plural-OBC identity/order, ten uniform sigma levels (nine layers), and a hash-bound manifest. Its independent TGE/source check must agree cell-for-cell with the Grid gate.
2. Return the exact OBC nodes to the TPXO worker. Invoke `$fvcom-tpxo-tides` to create the monotonic six-minute UTC elevation forcing for the complete run window. Require all discovered constituents; Galveston expects 22 and a different count blocks until explained.
   Require matching manifest/NetCDF `utide_exact_time_nodal_v1` provenance, UTide flags all false, version and builder hash. A nodal-method correction supersedes all forcing-dependent stages, including spin-up and restart benchmarks; preserve the old evidence and rerun with new immutable artifacts.
   If a standardized grid was published before terminal-order forcing existed, complete Grid Generation's `join-forcing` certificate revision and require `validate --require-submission-ready` to pass. Do not overwrite frozen grid-quality/remapping companions or clear their original findings to certify new forcing.
   For explicitly accepted retained inputs with documented preprocessing cleanup, the owning `certify_retained_grid_join.py` route may instead return a replay-verified retained certificate under its narrow unchanged-geometry/diagnosed-endpoint contract. Bind it in the preparation join and disclose absent generation intermediates. Fresh grids still require the complete standardized route; this exception never waives current quality, boundary, source-TGE, preconfiguration or forcing checks.
3. Invoke `$noaa-coops-tides` to discover regional water-level and current stations, retaining exact wet-polygon membership as evidence. With `water_level_mapping_policy=containing_cell_or_nearest_wet_cell`, outside water-level gauges use documented geometry-selected cell-centroid proxies; outside status and distance are not execution gates and do not require remeshing. Select before agreement statistics, preserve original gauge coordinates and report distance, basin/depth review and sampling method. Currents still require exact wet membership and downward-looking all-bin profiles; record instrument and period exclusions.
4. Invoke `$fvcom-namelist-configuration` to generate the final namelist and cell-based station file. Enable discharge in both river-bearing modes, and wind stress, variable pressure and the composite ocean elevation in both wind-bearing modes. The Columbia wind and factorial controls use uniform 101325 Pa with wind disabled. Keep temperature/salinity dynamics, tracer OBCs, mean-flow, wave, ice, biology, sediment, and particle forcing inactive for these barotropic experiments.
5. Recompute every file reference and hash. Do not submit a bundle whose mesh, OBC, forcing, namelist, executable, or station mapping disagrees.
   Have Run Control verify staged runtime permissions, including FVCOM's writable `.fvcomtestfile` marker, before freezing a submission. Hash agreement alone does not establish that initialization can write its required runtime files.

## Numerical Controls and Stability

Invoke `$fvcom-run-control` to derive the initial external step from the minimum element altitude and local gravity-wave speed at CFL 0.5, rounded down to 0.1 s. Choose `ISPLIT` so the initial internal step is no more than ten external steps and no more than the 2 m/s conservative advective limit. Set each OBC sponge radius to three local median boundary-edge lengths and coefficient to 0.0025.

Before freezing controls, align the internal step to all requested stage/output/restart times. For this six-minute-output experiment invoke controls with `--time-quantum-seconds 360`; retain the unaligned proposal as evidence. Require the independent namelist timing gate to pass for every stage and retry.

Run, one job at a time through `$kestrel-hpc`: input smoke, three-day canary including the full ramp, and seven-day spin-up. An attempt is stable only when `srun` succeeds, the debug log reaches `TADA!`, the requested final timestamp exists, and required NetCDF/restart files are readable.

Use `$kestrel-hpc`'s bounded read-only reconciliation when a terminal job has disappeared from the active queue and an ID query reports `Invalid job id specified`. This is within the authorized audit and needs no separate approval. Preserve the consumed check and original evidence, allow only the claimed reconciliation, and keep holds for active, ambiguous, conflicting or otherwise failed queries. Do not create a replacement schedule or relax the scientific gates. Adopt any authorization/evidence contract revision explicitly, preserving frozen stage code and cumulative repair limits.

On failure, let `$fvcom-run-control` create immutable attempts using only:

1. external-step multipliers 0.75, 0.50, 0.25;
2. deduplicated `ISPLIT` values baseline, half-baseline, 1;
3. sponge-radius multipliers 1, 2, 4;
4. sponge-coefficient multipliers 0.5, 1, 2;
5. the remaining deduplicated cross-product, ordered by increasing departure from baseline.

Update root `report.html` after every attempt. Never tune validation metrics, change the grid, add forcing physics, or edit the frozen source/executable in this loop. Stop only for a user stop or after the permitted finite strategy is exhausted and the evidence requires a grid, forcing-formulation, or source change.

## Benchmark, Production, and Validation

After a stable spin-up, invoke `$fvcom-benchmark` and `$kestrel-hpc` for sequential, identical 24-hour restart segments at ranks `1,2,4,8,13,26,52,104,156,208,312,416` on 104-core CPU nodes. Extend by 104 ranks while performance improves until two successive layouts are slower. Repeat the Pareto neighborhood three times. Report fastest, least-node-hour, and Pareto-knee layouts; use the knee for the 30-day run unless the request chooses another objective.

An explicit request overrides that exploratory default. For a focused campaign, record ranks, repeats, maximum rank, extension policy, and production objective in the request and benchmark plan; pass that plan to analysis. Without a serial benchmark, use the lowest successfully measured rank as the speedup/efficiency reference. Do not infer a serial time. Treat high-rank compatibility probes separately from performance records: independently test each requested rank, record actual compute-environment `MPI_TAG_UB`, and promote only successful probes to full 24-hour benchmarks. One failed probe must not hold other requested probes or valid production layouts. Communication failures do not authorize changes to a frozen model source or MPI environment.

If the explicit benchmark policy prohibits additional probes, that restriction also overrides the compatibility-probe default. Execute only the requested 24-hour layouts and replicate count; record any compatibility failure from those runs without adding a separate probe or extending the rank list.

Before monthly completion invoke `$fvcom-run-control`'s production audit with the frozen startup restart and input file map. Require exact startup-anchored IINT coverage, independent full-grid/restart clocks, required finite unmasked 3-D restart state, expected cadence/count, and rule version `startup_anchor_exact_clock_3d_v1`. Then invoke `$fvcom-tidal-validation`'s regional runner on retrieved station outputs and exact case manifests. Compare model elevation primarily with NOAA GMT/MSL astronomical predictions; retain available total observations as non-scoring diagnostics. Use each reference's exact common timestamps and disclose its mean offset, without implying a datum conversion. For prediction-only stations, preserve explicit requested-period observation-absence evidence in the eligible inventory and follow the owning validation gate; missing diagnostic observations do not erase valid predictions or permit fabricated data. Compare `ua/va` only with vertically weighted downward-looking all-bin profiles. Force all constituents but interpret only one-month-resolvable harmonics.

When adding observation output after a successful spin-up, preserve the certified
spin-up bundle/restart and create an explicit station-only derivative before the
first restart benchmark. Retain prior diagnostic rows and append comparisons;
only the mapping and station file may change. Bind the two-file revision and use
one identical revised bundle for every benchmark/probe and production. Existing
restart benchmarks validate the output revision; it does not require repeating
cold stability solely for changed station locations. Keep diagnostics separate
from comparison eligibility and never choose proxies by validation agreement.

Use two independent terminal fields:

- `workflow_status=validation_complete` when every comparison is reproducible and scientifically valid.
- `scientific_assessment=diagnostic-pass|diagnostic-advisory|invalid` for the physical result.

For initial accepted/fresh regional tests, informational research thresholds cannot trigger tuning or prevent otherwise complete, reproducible validation. If no eligible current observations exist in the requested period, explicitly report current validation unavailable and retain the station inventory; do not substitute an incompatible instrument. Missing required water-level data or invalid comparison preparation remains a documented blocker.

## Terminal States

Write exactly one current state in `project_status.json`: `initialized`, `awaiting_authentication`, `parallel_preparation`, `preparation_join`, `input_assembly`, `stability_smoke`, `stability_canary`, `stability_spinup`, `benchmarking`, `production`, `validation`, `validation_complete`, `waiting_user`, `user_stopped`, or `scope_exhausted`. `scope_exhausted` requires the complete allowed stability strategy and explicit causal evidence. Never call a staged, submitted, or merely stable case complete.
