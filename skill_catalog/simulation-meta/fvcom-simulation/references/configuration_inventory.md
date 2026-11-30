# FVCOM configurations and skill inventory

| Configuration | Practical application | Skills cued by task |
| --- | --- | --- |
| Barotropic tide | Estimate high-water timing and tidal currents at a harbor entrance. | Define the mesh (s2–s6), prepare tides and inputs (s7–s11), run (s13, s14), and validate against gauges (s12, s15). |
| Tide and river discharge | Estimate how a freshet changes water levels and estuarine storage. | Add river forcing (s17) from a gauge (s18) or modeled discharge (s19). Compare river and tide-only runs (s15). |
| Tide and weather | Reconstruct storm-driven water levels along an exposed coast. | Build surface forcing (s20) from one weather source (s21–s24). Assemble boundary elevation (s25) with offshore levels (s26 or s27). |
| Tide, weather and river discharge | Separate coastal surge and river contributions to compound flooding. | Combine river (s17–s19), surface (s20–s24), and open-boundary inputs (s25–s27). Compare matched runs (s15). |
| Freshwater temperature | Estimate summer stratification and water temperature at lake intakes. | Initialize from a lake analysis (s28, s34), prepare river and surface exchange (s17, s20–s24), and evaluate heat storage (s1). |
| Estuarine salinity | Estimate how far salt penetrates upstream toward freshwater intakes. | Initialize (s28, s37), prepare river flow (s17, s18), surface exchange (s20) and ocean salinity (s26 or s27, s29). Compare intake depths (s1). |
| Regional temperature and salinity | Assess shelf and island circulation and the transport of heat and salt. | Prepare ocean state and boundaries (s26–s29) and surface exchange (s20). Compare profiles with Argo (s30). |
| Computational benchmark | Choose a parallel layout for a forecast with a fixed delivery deadline. | Run identical restart segments (s13, s14) and compare throughput, node-hours and field differences (s16). |
| Designed tide-only experiment | Measure whether four AI agents can complete the same modeling task across six regions. | Use the 15-skill tide workflow (s1–s15) with a fresh grid, a 24-hour smoke run, and a 17-day production run. |

Task labels identify skills used together or offered as alternatives. All scenarios use the coordinating skill (s1). The tide-model row gives the shared preparation and execution steps for the barotropic scenarios. Each later row highlights the tasks specific to that configuration.

Select one regional NOAA model connector (s31–s38) when its domain, period and fields match a requested comparison. The lake and estuary examples also use compatible native fields for initialization. Historical wave conditions (s42) can supplement coastal storm comparisons.

Optional tasks include local mesh refinement (s39), river tracer preparation (s40), and visualization of simulated currents (s41). The designed experiment used 15 skills at its frozen revision. The broader inventory counts 42 capabilities, including one for HPC access and execution.

## Skill inventory

| ID | Skill | ID | Skill |
| --- | --- | --- | --- |
| s1 | fvcom-simulation | s22 | era5-fetcher |
| s2 | fvcom-region-bpoly | s23 | cfsv2-fetcher |
| s3 | gshhs-coastline | s24 | cfsr-fetcher |
| s4 | fvcom-bdry-arc | s25 | fvcom-boundary-waterlevel-forcing |
| s5 | cudem-bathy | s26 | glorys-fetcher |
| s6 | fvcom-grid-generation | s27 | hycom-fetcher |
| s7 | tpxo9v5-data-fetcher | s28 | fvcom-initialization |
| s8 | fvcom-build | s29 | fvcom-boundary-ts-forcing |
| s9 | fvcom-namelist-configuration | s30 | argo-fetcher |
| s10 | fvcom-preconfiguration | s31 | cbofs-fetcher |
| s11 | fvcom-tpxo-tides | s32 | ciofs-fetcher |
| s12 | noaa-coops-tides | s33 | dbofs-fetcher |
| s13 | fvcom-run-control | s34 | great-lakes-ofs-fetcher |
| s14 | HPC connection and execution | s35 | nyofs-fetcher |
| s15 | fvcom-tidal-validation | s36 | sjrofs-fetcher |
| s16 | fvcom-benchmark | s37 | sscofs-fetcher |
| s17 | fvcom-river-forcing | s38 | wcofs-fetcher |
| s18 | usgs-rivers | s39 | fvcom-regional-grid-refinement |
| s19 | glofas-data-fetcher | s40 | fvcom-microplastic-forcing |
| s20 | fvcom-surface-fluxes-forcing | s41 | fvcom-velocity-tracer-movie |
| s21 | hrrr-fetcher | s42 | noaa-ww3-fetcher |
