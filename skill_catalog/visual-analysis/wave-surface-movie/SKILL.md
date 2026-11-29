---
name: wave-surface-movie
description: Render ocean-lit GIF/MP4 movies with synchronized top-view elevation contours and a camera-footprint locator, or diagnostic 3D plots, from phase-resolving free-surface elevation on projected rectilinear NetCDF grids. Use for stochastic wave visualization, water materials, timing and domain Hm0/Tp annotations. Preserve native waves and masks; label display exaggeration and optional cosmetic ripple lighting. Not for velocity fields, layer interfaces or unstructured meshes.
---

# Wave Surface Movie

Turn a saved elevation cube into an ocean-surface movie. Work from existing results; this skill does not launch or alter an ocean simulation.

## Workflow

1. Inspect the manifest or explicit inputs with the bundled CLI. Confirm metre coordinates/elevations, positive-up surface elevation, regular high-frequency sampling, datum, wet mask, sponge mask and statistics window.
2. Choose a bounded physical-time clip and a longer representative statistics window. Keep every selected native time step; 10 fps gives 5x playback for 0.5-second records.
3. Choose the renderer. For natural ocean appearance use the OpenGL path below: smooth normals, sky reflection, sunlight and a blue-green or deep-blue palette. Use the CPU diagnostic renderer when axes and elevation-anomaly colors are needed.
4. For remote results use the applicable HPC skill and a small compute allocation for scalar preparation. Transfer a compact scene for local GPU rendering, or render diagnostics near the data. Avoid whole velocity-file transfers.
5. Check the decoded movies, first/middle/last appearance, masks and annotated clocks. Confirm the main view and top-view panel use identical source frames and times, and that the gold locator encloses the main camera's mean-water footprint. Report actual time, memory and file size.

## Ocean appearance

Read [the ocean-rendering workflow](references/ocean_rendering.md) for preparation, dependencies, full-nest versus detail views, colors and optional material texture.

~~~bash
python scripts/prepare_ocean_scene.py --manifest /case/output/dataset_manifest.json \
  --analysis-report /case/visualization/diagnostic.json --climate-cache /case/visualization/wave_climate.nc \
  --start-s 1800 --end-s 1920 --output /case/visualization/surface_scene.nc

python scripts/ocean_surface_movie.py --scene /case/visualization/surface_scene.nc \
  --palette blue-green --view detail --output /project/visualization/ocean.gif
~~~

The ocean renderer defaults to native geometry, true vertical scale, no cosmetic ripples, a detail view and GIF plus MP4 output. A synchronized contour sidebar shows the full domain with a gold camera-footprint box; --no-top-view omits it. The sidebar uses actual elevation anomalies with a fixed meter scale, independently of the ocean material and display exaggeration. Prefer MP4 for subtle reflection gradients. Offer --view overview when domain coverage matters. A modest labeled --vertical-exaggeration 4 can help show long swells. --material-ripples 0.018 adds explicitly labeled optical texture; it never displaces the modeled surface or enters wave statistics.

## CPU diagnostic view

~~~bash
python scripts/wave_surface_movie.py inspect --manifest /case/output/dataset_manifest.json

python scripts/wave_surface_movie.py gif \
  --manifest /case/output/dataset_manifest.json \
  --start-s 1800 --end-s 1920 --stats-start-s 0 --stats-end-s 3600 \
  --fps 10 --mesh-stride 3 --vertical-exaggeration 200 \
  --output /project/visualization/wave_surface.gif
~~~

Repeat --input instead of --manifest for generic files. Variable overrides are --eta-var, --time-var, --x-var, --y-var, --wet-var and --sponge-var. Windows commands can be entered on one line.

## Scientific rules

- Estimate local temporal variances and local spectra first, then average their energy using native-grid control-volume areas. Averaging elevation across the domain first cancels opposing wave phases.
- Display energy-equivalent domain Hm0 and the peak period of the area-averaged spectrum. Keep wave climate at native resolution regardless of display stride or exaggeration.
- Exclude the numerical sponge and points that are not consistently finite/wet throughout the statistics window. Record the included area and coverage.
- Use source elevation for geometry. Keep datum, source time, playback speed and vertical exaggeration explicit. Diagnostic colors show departure from the local mean; ocean colors represent illustrative light/material rather than an elevation scale.
- Keep optional cosmetic fine-ripple normals confined to lighting, off by default and visibly labeled. Do not add geometric waves, foam, inferred pier geometry or fabricated velocity/forcing data.
- Coarse faces must be wet throughout their complete source-grid footprint. Never bridge land or interpolate missing wave records.
- Read HDF5-aligned time slabs. Do not reread large compressed time chunks once per frame or hash unrelated velocity payloads merely to render elevation.
- Treat stochastic GIF loops as excerpt restarts. Do not invent waves or crossfade the last physical state into the first.

The diagnostic CLI provides inspect_inputs and create_gif library entrypoints. Read [the input/output contract](references/output_contract.md) for metric definitions, units, cache identity and provenance.

Run scripts/selftest_wave_surface_movie.py for climate/diagnostics and scripts/selftest_ocean_surface_movie.py for the GPU scene/material path, then the skill-creator validator before installing. Keep movies, scene files, caches, model data and private receipts outside this package.
