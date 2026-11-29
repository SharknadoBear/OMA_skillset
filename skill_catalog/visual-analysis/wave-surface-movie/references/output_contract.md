# Input, climate and movie contract

## Input

The reusable v1 input is a positive-up surface-elevation cube with dimensions exactly (time,y,x), one-dimensional increasing projected x/y coordinates in metres, explicit metre elevation units, and a binary wet mask of shape (y,x) or (time,y,x). Variable names are configurable. A static binary sponge mask is used when available. Missing sponge metadata means no sponge is inferred.

Accept either a SWASH dataset manifest, resolving its file names relative to that manifest, or explicit NetCDF files. Preserve geometry, datum and time-unit/calendar conventions across files. Sort all records; identical repeated endpoints are accepted once, conflicting duplicates and time gaps are rejected. There is no time snapping or interpolation.

Supported time units are seconds, minutes, hours and days, optionally with a CF epoch. Movie window arguments are inclusive elapsed seconds relative to the earliest source record. Preserve the original time units and origin in the report; elapsed simulation time is never advertised as observation UTC. A SWASH manifest supplies its spin-up as the model-clock offset; otherwise --model-time-offset-s is explicit and defaults to zero.

## Domain wave climate

The analysis domain consists of points finite and wet during the complete statistics window and outside the sponge. Areas are nodal dual control volumes derived from x/y spacings, with half widths at outer edges. Record the included area and its fraction of the available wet-water union.

For local temporal means mu_i and population variances m0_i:

    m0_domain = sum(A_i * m0_i) / sum(A_i)
    Hm0_domain = 4 * sqrt(m0_domain)

This is energy-equivalent domain wave height, not an arithmetic mean of local wave heights. The PSD is obtained by averaging local one-sided PSDs with the same area weights. Tp is the reciprocal of its maximum-power nonzero frequency.

Use periodic Hann Welch segments of min(2048,N) samples, 50% overlap, constant detrending, mean averaging, density scaling and no zero padding. A zero-energy sea has Hm0=0 and an undefined Tp. This workflow assumes wave-resolving input; it does not automatically remove tides or nonstationary weather trends.

Read elevation/masks in source-chunk-aligned temporal slabs. Use a temporary scalar-only memory map and bounded 1024-point spectral tiles. Accumulate in float64. Remove the large temporary map on exit. The retained compact climate NetCDF contains the mean elevation, variance, analysis mask, control-volume area, averaged PSD, frequency coordinate and scalar metrics.

Cache identity includes source file size/mtime, geometry/clock fingerprints, variable mappings, statistics window, source-manifest identity and processing source hash. Recompute when identity changes. Manifest-provided full-file SHA-256 values are recorded as expected hashes, not falsely reported as reverified when only scalar variables were read.

## CPU diagnostic rendering and outputs

- Render actual metre elevations with a fixed camera (30 degrees elevation, -120 degrees azimuth), fixed axis limits, fixed symmetric 99th-percentile anomaly color limits and a fixed blue-to-white palette. A flat sea uses a 1 cm fallback range.
- Use explicit conservative quadrilateral faces at the requested stride. Do not invoke implicit additional 50-by-50 surface downsampling.
- Exaggeration affects displayed aspect only, never elevations, spectrum or wave-height statistics.
- Annotate recorded/model clocks, statistics-window length, domain Hm0/Tp, playback ratio, datum, source/display grid and exaggeration.
- Save a looping Pillow GIF with constant centisecond-representable frame durations. Preserve every selected native record; a new loop restarts the excerpt without fabricated transitions.
- Decode the completed GIF and compare every frame with the quantized rendered image before atomic publication. Check frame count, pixel dimensions, durations and hashes.

Outputs are the GIF, a midpoint PNG, compact climate NetCDF and JSON report. The report records source identities, variables and units, clock selection, mask/area coverage, metric methods, fixed rendering settings, source/rendered frame hashes, output checksums, runtime/memory and temporary cleanup.

## Ocean rendering

The optional OpenGL path is described in [ocean_rendering.md](ocean_rendering.md). It uses the same full-window climate, native conservative triangles and smooth normals, with a perspective camera and reflective water material. Its colors are illustrative illumination, not elevation-anomaly values. The default vertical scale is 1x. Optional fine-ripple normals change lighting only, remain off by default, and are labeled cosmetic when enabled. They do not alter geometry, elevations, velocities or wave climate.

The synchronized contour sidebar is enabled by default; --no-top-view omits it. The main and sidebar consume identical source elevation frames and times. Sidebar colors are elevation minus local full-window mean, with a fixed meter scale and conservative wet mask. A gold outline locates the main camera's mean-water footprint. The JSON records panel dimensions, synchronization hashes, scale and projected footprint. See the ocean workflow for layout and scientific details.

## Runtime

Python 3.11+ with NumPy, SciPy, netCDF4, Matplotlib and Pillow. The CPU diagnostic path uses Agg. The ocean path additionally uses ModernGL/OpenGL 3.3 and imageio-ffmpeg for MP4; it requires no Blender, CUDA or web service.

References:

- [SciPy Welch PSD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
- [Matplotlib 3D collection](https://matplotlib.org/stable/api/_as_gen/mpl_toolkits.mplot3d.art3d.Poly3DCollection.html)
- [Pillow GIF behavior](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif)
