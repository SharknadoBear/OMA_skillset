# Ocean-lit rendering

Use this mode when the user wants water that looks like an ocean rather than an elevation chart. The renderer uses native conservative triangles, smooth normals from those triangles, a fixed perspective camera, Fresnel sky reflection and GGX sunlight. Colors and lighting are illustrative. Wave geometry and source-frame identities remain traceable to NetCDF.

## Preparation near the data

Reuse a successful diagnostic JSON report and its matching climate NetCDF. If these do not exist, run wave_surface_movie.py gif first to calculate climate over the intended long window. A short diagnostic clip is sufficient; for example, select --start-s 0 --end-s 1 while retaining --stats-start-s 0 --stats-end-s 3600. This avoids rendering an unwanted long diagnostic movie.

~~~bash
python scripts/prepare_ocean_scene.py \
  --manifest /case/output/dataset_manifest.json \
  --analysis-report /case/visualization/diagnostic.json \
  --climate-cache /case/visualization/wave_climate.nc \
  --start-s 1800 --end-s 1920 \
  --output /case/visualization/surface_scene.nc
~~~

Preparation validates the immutable source fingerprint, climate checksum, cache fingerprint and climate summary against the prior report. It reads only the selected elevation slabs and masks. The portable wave_ocean_scene_v1 NetCDF retains native eta, coordinates, full-window mean elevation and analysis mask, original recorded times/model offset, climate summary and source-frame hashes. A neighboring JSON records the scene checksum and provenance.

Transfer the bounded scene to a graphics-capable machine with the applicable HPC skill. Scalar extraction belongs on a small compute allocation; the graphics renderer does not need to run on an HPC login node.

## Local rendering

~~~bash
python -m pip install -r requirements-ocean.txt
python scripts/ocean_surface_movie.py --scene /project/surface_scene.nc \
  --palette blue-green --view detail --output /project/ocean.gif
~~~

ModernGL needs an OpenGL 3.3 context. Its default headless context uses WGL on Windows; a compatible local integrated GPU is sufficient. Use the CPU diagnostic mode if no suitable graphics context is available. Do not silently substitute a different image style after a failed context creation.

- detail fits a camera to a large wet patch to show waves filling the image. Its climate annotation still describes the complete analysis domain.
- overview shows the domain water footprint, with dry/sponge areas left as background. It does not fabricate beaches, terrain, buildings or pier structures.
- --palette blue-green or --palette deep-blue changes water/sky colors. --water-color '#0f4050' overrides body color. --sun-strength adjusts illustrative glint brightness.
- --vertical-exaggeration 1 is the default. For gentle long-period swell, a labeled value such as 4 can make shapes easier to see without the mountain-like appearance of very large exaggeration.
- --material-ripples 0 disables cosmetic texture, the default. A small opt-in value such as 0.018 adds fine optical normal variations to the water material. This is not resolved SWASH energy, foam, or a new wind-wave realization. It never displaces the source geometry, and the movie labels it “Cosmetic fine-ripple lighting.” Disable it when interpreting resolved surface slopes or synthetic optical textures as physical observations.
- A top-view contour panel is included beside the main view. --no-top-view restores the single-panel layout. Width/height arguments still control the main view and its camera; adding the sidebar does not crop or stretch the ocean view.

~~~bash
python scripts/ocean_surface_movie.py --scene /project/surface_scene.nc \
  --view detail --palette blue-green --vertical-exaggeration 4 \
  --material-ripples 0.018 --output /project/ocean_presentation.gif
~~~

## Validation and outputs

Defaults are a 960x640 main view plus a 400x640 sidebar, for a 1360x640 movie, with 2x ocean supersampling and 10 fps. Every selected native record is retained. The GIF uses a common palette sampled from first/middle/last images; MP4 preserves gradients better. --no-mp4 omits video. --start-frame and --frames support inexpensive style previews without changing the statistics window.

The sidebar consumes the same eta[k] and timestamp as the main renderer in each frame. It displays eta minus the full-statistics-window local time mean. The fixed symmetric range is the clip's 99th percentile absolute anomaly with a 1 cm minimum; extremes saturate at the ends of the colorbar. Twenty color bands use native cells averaged over their four corner nodes. Thin contour lines use the native nodal anomalies. Both omit any cell touching an excluded wet-mask node. Display exaggeration and cosmetic lighting never enter the contour values.

The gold locator is the main viewport's perspective projection onto the domain-mean-water plane, excluding its top/bottom annotation bands. It is an approximate footprint for the moving exaggerated surface. It is static for a fixed camera; the contours inside and outside it animate with the main view. Grid axes are kilometers from the southwest grid origin. The full projected-coordinate footprint and origin are saved in the report. A viewport extending beyond the model domain is clipped at the map axes.

The JSON report records source/scene/code hashes (including the sidebar helper), native frame hashes, climate, actual clocks, camera/coordinate origin, geometry scale, color/material settings, GPU/driver identity, software versions and runtime. Its top_view entry includes panel times, source/anomaly hashes, fixed scale and footprint. The main and sidebar source hashes and times must match for every frame. Preparation and rendering reject changed source values. GIF decoding must reproduce every quantized RGB frame and clock. MP4 decoding must reproduce the count/fps and pass a sampled mean RGB error threshold of 6/255. First/middle/last PNGs support visual review.

Run selftest_ocean_surface_movie.py on the graphics machine. It checks native clip/timing preservation, analytic plane normals, unchanged climate/source hashes across styles, changed-source rejection, decoded GIF/MP4 behavior, panel synchronization/anomaly values, footprint round-trip projection and optional standalone output.

Primary implementation references: [ModernGL context creation](https://moderngl.readthedocs.io/en/stable/topics/context.html), [framebuffer readback](https://moderngl.readthedocs.io/en/stable/reference/framebuffer.html), [imageio-ffmpeg frame API](https://github.com/imageio/imageio-ffmpeg).
