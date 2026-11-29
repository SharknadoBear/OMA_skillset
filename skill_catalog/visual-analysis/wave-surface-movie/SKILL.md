---
name: wave-surface-movie
description: Render economical 3D GIFs from phase-resolving ocean free-surface elevation fields on projected rectilinear NetCDF grids. Use for stochastic wave-surface movies with simulation timing, area-energy Hm0/Tp, wet/sponge masks, fixed scales, and explicit vertical exaggeration. Not for tidal water-level movies, velocity fields, layer interfaces, or unstructured meshes.
---

# Wave Surface Movie

Turn a saved elevation cube into a quantitative 3D wave-surface GIF. Work from existing results; this skill does not launch or alter an ocean simulation.

## Workflow

1. Inspect the manifest or explicit inputs with the bundled CLI. Confirm metre coordinates/elevations, positive-up surface elevation, regular high-frequency sampling, datum, wet mask, sponge mask and statistics window.
2. Choose a bounded physical-time clip and a longer representative statistics window. Defaults are a two-minute clip, native time steps, 10 fps, 800 pixels, mesh stride 3, and 200x labeled vertical exaggeration.
3. Run scalar extraction, climate calculation and rendering near the data. For remote results use the applicable HPC skill and a small compute allocation; transfer the GIF and compact evidence rather than whole velocity files.
4. Check the decoded GIF frame count/durations, first/middle/last appearance, land boundaries, source-frame changes, fixed scales and annotated clocks. Report actual time, memory and file size.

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
- Use actual elevation for surface height and its departure from the local statistics-window mean for color. Keep datum, source time, playback speed and vertical exaggeration explicit.
- Coarse faces must be wet throughout their complete source-grid footprint. Never bridge land or interpolate missing wave records.
- Read HDF5-aligned time slabs. Do not reread large compressed time chunks once per frame or hash unrelated velocity payloads merely to render elevation.
- Treat stochastic GIF loops as excerpt restarts. Do not invent waves or crossfade the last physical state into the first.

The CLI provides inspect_inputs and create_gif library entrypoints. Read [the input/output contract](references/output_contract.md) for metric definitions, units, cache identity and provenance.

Run scripts/selftest_wave_surface_movie.py, then the skill-creator validator before installing. Keep generated movies, NetCDF caches, model data and private execution receipts outside this package.
