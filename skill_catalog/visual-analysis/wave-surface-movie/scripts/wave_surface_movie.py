#!/usr/bin/env python3
"""Render a phase-resolved rectilinear ocean surface and area-energy wave climate."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np
from netCDF4 import Dataset
from scipy.signal import get_window, welch


VERSION = "wave_surface_movie_v1"
METRES = {"m", "meter", "meters", "metre", "metres"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(partial, path)


def values(variable, key=slice(None), dtype="f8") -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.asarray(variable[key], dtype=dtype), np.nan), dtype=dtype)


def binary(variable, key=slice(None)) -> np.ndarray:
    data = np.asarray(np.ma.filled(variable[key], 0))
    if not np.isin(data, [0, 1]).all():
        raise ValueError("Wet/sponge masks must contain binary 0/1 values")
    return data.astype(bool)


def seconds_factor(units: str) -> float:
    unit = units.lower().split(" since ")[0].strip()
    for names, factor in [
        ({"s", "sec", "second", "seconds"}, 1.),
        ({"min", "minute", "minutes"}, 60.),
        ({"h", "hr", "hour", "hours"}, 3600.),
        ({"d", "day", "days"}, 86400.),
    ]:
        if unit in names:
            return factor
    raise ValueError(f"Unsupported time units: {units!r}")


@dataclass(frozen=True)
class Variables:
    eta: str = "eta"
    time: str = "time"
    x: str = "x"
    y: str = "y"
    wet: str = "wet"
    sponge: str = "boundary_sponge"


class SurfaceSource:
    """Index immutable source records; read only scalar elevation and masks."""

    def __init__(self, inputs: Sequence[str | Path] = (), *, manifest: str | Path | None = None,
                 variables: Variables = Variables()):
        self.variables = variables
        self.manifest_sha256 = None
        self.model_time_offset_s = 0.
        expected = {}
        if manifest:
            if inputs:
                raise ValueError("Choose either a manifest or explicit input files")
            path = Path(manifest).expanduser().resolve()
            payload = json.loads(path.read_text())
            self.manifest_sha256 = digest(path.read_bytes())
            inputs = [path.parent / item["name"] for item in payload["files"]]
            expected = {str((path.parent / item["name"]).resolve()): item.get("sha256")
                        for item in payload["files"]}
            self.model_time_offset_s = float(payload.get("configuration", {}).get("spinup_s", 0))
        self.paths = list(dict.fromkeys(Path(p).expanduser().resolve() for p in inputs))
        if not self.paths:
            raise ValueError("At least one input file is required")
        self.identities = []
        self.records = []
        self.duplicates_removed = 0
        self.cache_dtype = np.dtype("f4")
        reference = None
        for file_index, path in enumerate(self.paths):
            stat = path.stat()
            with Dataset(path) as nc:
                e, t, x, y = (nc[n] for n in (variables.eta, variables.time, variables.x, variables.y))
                if x.ndim != 1 or y.ndim != 1 or t.ndim != 1:
                    raise ValueError("Rectilinear one-dimensional x, y and time coordinates are required")
                if e.dimensions != (t.dimensions[0], y.dimensions[0], x.dimensions[0]):
                    raise ValueError("Elevation dimensions must be (time, y, x)")
                for var in (e, x, y):
                    if str(getattr(var, "units", "")).lower().strip() not in METRES:
                        raise ValueError(f"{var.name}: explicit metre units are required")
                if str(getattr(e, "positive", "up")).lower() != "up":
                    raise ValueError("Elevation must be positive upward")
                xx, yy = values(x), values(y)
                if min(len(xx), len(yy)) < 2 or not np.isfinite(xx).all() or not np.isfinite(yy).all():
                    raise ValueError("At least two finite coordinate values per axis are required")
                if np.any(np.diff(xx) <= 0) or np.any(np.diff(yy) <= 0):
                    raise ValueError("Coordinates must be strictly increasing")
                sponge = binary(nc[variables.sponge]) if variables.sponge in nc.variables else np.zeros(e.shape[1:], bool)
                if sponge.shape != e.shape[1:]:
                    raise ValueError("The sponge mask must be a static (y,x) field")
                if variables.wet not in nc.variables:
                    raise ValueError("An explicit wet mask is required")
                w = nc[variables.wet]
                if w.dimensions not in (e.dimensions, e.dimensions[1:]):
                    raise ValueError("Wet mask dimensions must be (y,x) or (time,y,x)")
                units = str(getattr(t, "units", ""))
                calendar = str(getattr(t, "calendar", "standard"))
                clock = values(t) * seconds_factor(units)
                if len(clock) != e.shape[0] or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
                    raise ValueError("Each file needs a finite increasing time coordinate")
                datum = str(getattr(nc, "vertical_datum", getattr(e, "vertical_datum", "unspecified")))
                crs = str(getattr(nc, "horizontal_reference_system", "projected metric grid"))
                signature = (digest(xx.tobytes()+yy.tobytes()+sponge.tobytes()),
                             units, calendar, datum, crs, e.shape[1:])
                if reference is not None and signature != reference:
                    raise ValueError("Geometry, datum, masks or time conventions change between files")
                reference = signature
                self.x, self.y, self.sponge = xx, yy, sponge
                self.datum, self.crs, self.time_units = datum, crs, units
                self.geometry_sha256 = signature[0]
                dtype = np.dtype(e.dtype)
                if dtype.kind != "f" or dtype.itemsize > 4:
                    self.cache_dtype = np.dtype("f8")
                chunks = e.chunking()
                slab = int(chunks[0]) if isinstance(chunks, (list, tuple)) else 128
                self.identities.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    expected_sha256=expected.get(str(path)), full_file_sha256_reverified=False,
                    elevation_chunks=chunks, read_slab_frames=max(1, min(slab, 256))))
                self.records.extend((float(stamp), file_index, i) for i, stamp in enumerate(clock))
        self.records.sort()
        unique = []
        for record in self.records:
            if unique and record[0] == unique[-1][0]:
                with Dataset(self.paths[record[1]]) as left, Dataset(self.paths[unique[-1][1]]) as right:
                    a, wa = self._read(left, slice(record[2], record[2]+1))
                    b, wb = self._read(right, slice(unique[-1][2], unique[-1][2]+1))
                    if not np.array_equal(a, b, equal_nan=True) or not np.array_equal(wa, wb):
                        raise ValueError("Conflicting duplicate time records")
                self.duplicates_removed += 1
            else:
                unique.append(record)
        self.records = unique
        if len(unique) < 8:
            raise ValueError("At least eight distinct records are required")
        absolute = np.array([r[0] for r in unique])
        self.time_zero_source_seconds = float(absolute[0])
        self.times = absolute-absolute[0]
        self.dt = float(np.median(np.diff(self.times)))
        if not np.allclose(np.diff(self.times), self.dt, rtol=1e-6, atol=max(1e-7, self.dt*1e-6)):
            raise ValueError("Time gaps or irregular cadence; wave records are never snapped or interpolated")
        self.shape = (len(self.y), len(self.x))
        self.fingerprint = digest(canonical(dict(files=self.identities, variables=vars(variables),
            geometry=self.geometry_sha256, clock=digest(self.times.tobytes()),
            manifest=self.manifest_sha256)).encode())

    def _read(self, nc, key):
        e = values(nc[self.variables.eta], key, self.cache_dtype)
        w = nc[self.variables.wet]
        wet = binary(w, key) if w.ndim == 3 else np.broadcast_to(binary(w), e.shape)
        return e, wet

    def select(self, start: float | None, end: float | None) -> np.ndarray:
        lo = self.times[0] if start is None else float(start)
        hi = self.times[-1] if end is None else float(end)
        tolerance = max(1e-7, self.dt*1e-6)
        if not np.isfinite([lo, hi]).all() or lo > hi or lo < -tolerance or hi > self.times[-1]+tolerance:
            raise ValueError("Requested window falls outside the source clock")
        indices = np.flatnonzero((self.times >= lo-tolerance) & (self.times <= hi+tolerance))
        if not len(indices):
            raise ValueError("Empty time window")
        return indices

    def blocks(self, indices):
        """Contiguous, chunk-aligned slabs; never reread a full HDF5 chunk per frame."""
        position = 0
        while position < len(indices):
            _, file_index, first = self.records[int(indices[position])]
            stop = position+1
            while stop < len(indices):
                _, f, k = self.records[int(indices[stop])]
                if f != file_index or k != first+(stop-position):
                    break
                stop += 1
            last = first+(stop-position)
            slab = self.identities[file_index]["read_slab_frames"]
            with Dataset(self.paths[file_index]) as nc:
                for edge in range((first//slab)*slab, last, slab):
                    a, b = max(first, edge), min(last, edge+slab)
                    eta, wet = self._read(nc, slice(a, b))
                    valid = wet & np.isfinite(eta) & ~self.sponge[None, :, :]
                    offset = position+a-first
                    yield offset, eta, valid
            position = stop

    def inspection(self):
        return dict(schema=VERSION, inputs=self.identities, source_fingerprint=self.fingerprint,
            geometry_sha256=self.geometry_sha256, source_manifest_sha256=self.manifest_sha256,
            shape=list(self.shape), records=len(self.times), interval_s=self.dt,
            elapsed_start_s=float(self.times[0]), elapsed_end_s=float(self.times[-1]),
            time_units=self.time_units, time_zero_source_seconds=self.time_zero_source_seconds,
            model_time_offset_s=self.model_time_offset_s, vertical_datum=self.datum, crs=self.crs,
            duplicates_removed=self.duplicates_removed, excluded_sponge_points=int(self.sponge.sum()),
            scalar_cache_bytes=int(len(self.times)*np.prod(self.shape)*self.cache_dtype.itemsize))

    def verify_unchanged(self):
        for identity in self.identities:
            stat = Path(identity["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (identity["bytes"], identity["mtime_ns"]):
                raise ValueError("An input file changed during scalar processing")


def cell_areas(x, y):
    """Node-centred dual control volumes, half-width at each outer edge."""
    def widths(axis):
        result = np.empty(len(axis), dtype="f8")
        result[0], result[-1] = .5*(axis[1]-axis[0]), .5*(axis[-1]-axis[-2])
        result[1:-1] = .5*(axis[2:]-axis[:-2])
        return result
    return np.outer(widths(y), widths(x))


def climate_from_cache(cache, source, times, always, any_valid, *, tile_points=1024):
    """Spatially average local variances and PSDs, never the elevation signal."""
    indices = np.flatnonzero(always)
    if len(times) < 8 or not len(indices):
        raise ValueError("Insufficient consistently wet data for wave climate")
    areas = cell_areas(source.x, source.y)
    mean = np.full(source.shape, np.nan)
    variance = np.full(source.shape, np.nan)
    flat = cache.reshape((len(times), -1))
    nperseg = min(2048, len(times))
    window = get_window("hann", nperseg, fftbins=True)
    psd_sum = np.zeros(nperseg//2+1)
    for start in range(0, len(indices), tile_points):
        selected = indices[start:start+tile_points]
        data = np.asarray(flat[:, selected], dtype="f8")
        local_mean = data.mean(axis=0)
        data -= local_mean
        local_variance = np.mean(data*data, axis=0)
        frequency, power = welch(data, fs=1/source.dt, window=window,
            nperseg=nperseg, noverlap=nperseg//2, nfft=nperseg,
            detrend="constant", scaling="density", average="mean", axis=0)
        weights = areas.ravel()[selected]
        psd_sum += np.sum(power*weights[None, :], axis=1)
        mean.ravel()[selected] = local_mean
        variance.ravel()[selected] = local_variance
    area = float(areas[always].sum())
    psd = psd_sum/area
    m0 = float(np.sum(variance[always]*areas[always])/area)
    tp = None if m0 < 1e-20 else float(1/frequency[1+np.argmax(psd[1:])])
    summary = dict(Hm0_m=4*float(np.sqrt(max(0, m0))), Tp_s=tp, m0_m2=m0,
        mean_eta_m=float(np.sum(mean[always]*areas[always])/area),
        analysis_area_m2=area, wet_points=int(always.sum()),
        consistently_wet_area_fraction=float(area/areas[any_valid].sum()),
        analysis_start_s=float(times[0]), analysis_end_s=float(times[-1]), samples=len(times),
        estimator=dict(Hm0="4*sqrt(area-weighted local population variance)",
            Tp="Peak of area-weighted local one-sided PSDs; zero frequency excluded",
            window="periodic Hann", nperseg=nperseg, noverlap=nperseg//2,
            detrend="constant", scaling="density", spatial_statistics_resolution="native"))
    return dict(summary=summary, mean=mean, variance=variance, mask=always,
                area=areas, frequency=frequency, psd=psd)


def save_climate(path, source, climate, fingerprint):
    partial = path.with_name(path.name+".partial")
    with Dataset(partial, "w") as nc:
        for name, size in [("y", source.shape[0]), ("x", source.shape[1]),
                           ("frequency", len(climate["frequency"]))]:
            nc.createDimension(name, size)
        nc.fingerprint = fingerprint
        nc.summary_json = canonical(climate["summary"])
        nc.vertical_datum = source.datum
        for name, dims, data, units in [
            ("x", ("x",), source.x, "m"), ("y", ("y",), source.y, "m"),
            ("mean_eta", ("y", "x"), climate["mean"], "m"),
            ("variance_eta", ("y", "x"), climate["variance"], "m2"),
            ("cell_area", ("y", "x"), climate["area"], "m2"),
            ("frequency", ("frequency",), climate["frequency"], "Hz"),
            ("domain_psd", ("frequency",), climate["psd"], "m2 Hz-1")]:
            var = nc.createVariable(name, "f8", dims, zlib=True, complevel=1)
            var[:] = data
            var.units = units
        nc.createVariable("analysis_wet", "u1", ("y", "x"), zlib=True)[:] = climate["mask"]
    os.replace(partial, path)


def load_climate(path, fingerprint):
    if not path.exists():
        return None
    with Dataset(path) as nc:
        if getattr(nc, "fingerprint", "") != fingerprint:
            return None
        return dict(summary=json.loads(nc.summary_json), mean=values(nc["mean_eta"]),
                    mask=binary(nc["analysis_wet"]))


def face_indices(mask, stride):
    """Omit any coarse quadrilateral spanning even an interior dry source node."""
    if stride < 1:
        raise ValueError("Mesh stride must be positive")
    rows = np.unique(np.r_[np.arange(0, mask.shape[0], stride), mask.shape[0]-1])
    cols = np.unique(np.r_[np.arange(0, mask.shape[1], stride), mask.shape[1]-1])
    faces = []
    for j0, j1 in zip(rows[:-1], rows[1:]):
        for i0, i1 in zip(cols[:-1], cols[1:]):
            if mask[j0:j1+1, i0:i1+1].all():
                faces.append([(j0, i0), (j0, i1), (j1, i1), (j1, i0)])
    if not faces:
        raise ValueError("No all-wet surface faces at the selected mesh stride")
    return np.asarray(faces, dtype="i4")


def clock_label(seconds):
    return f"{int(seconds)//60:02d}:{seconds%60:04.1f}"


def render_movie(source, clip, times, climate, output, preview, *, fps=10., mesh_stride=3,
                 vertical_exaggeration=200., pixels=800, title="Phase-resolved wave surface",
                 model_time_offset_s=0.):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image, ImageSequence

    if not np.isfinite([fps, vertical_exaggeration]).all() or min(fps, vertical_exaggeration) <= 0:
        raise ValueError("FPS and vertical exaggeration must be finite and positive")
    if pixels < 256:
        raise ValueError("Image size must be at least 256 pixels")
    duration = int(round(1000/fps/10))*10
    if duration < 10:
        raise ValueError("Requested FPS exceeds GIF clock resolution")
    mask, mean = climate["mask"], climate["mean"]
    faces = face_indices(mask, mesh_stride)
    j, i = faces[:, :, 0], faces[:, :, 1]
    anomaly = clip[:, mask].astype("f8")-mean[mask]
    if not np.isfinite(anomaly).all():
        raise ValueError("Movie window contains unavailable analysis-water values")
    limit = max(.01, float(np.quantile(np.abs(anomaly), .99)))
    zlo, zhi = float(np.min(clip[:, mask])), float(np.max(clip[:, mask]))
    padding = max(.01, .05*(zhi-zlo))
    zlo, zhi = zlo-padding, zhi+padding
    norm = Normalize(-limit, limit, clip=True)
    cmap = plt.get_cmap("Blues_r")
    vertices = np.empty((len(faces), 4, 3))
    vertices[:, :, 0] = (source.x[i]-source.x[0])/1000
    vertices[:, :, 1] = (source.y[j]-source.y[0])/1000
    vertices[:, :, 2] = clip[0, j, i]
    fig = plt.figure(figsize=(pixels/100, pixels/100), dpi=100, facecolor="white")
    ax = fig.add_axes([.01, .14, .84, .70], projection="3d")
    surface = Poly3DCollection(vertices, edgecolors="none", antialiased=False, zsort="average")
    ax.add_collection3d(surface)
    ax.set(xlim=(0, (source.x[-1]-source.x[0])/1000),
           ylim=(0, (source.y[-1]-source.y[0])/1000), zlim=(zlo, zhi),
           xlabel="Grid X (km)", ylabel="Grid Y (km)",
           zlabel=f"Elevation (m; {source.datum})")
    ax.set_box_aspect((source.x[-1]-source.x[0], source.y[-1]-source.y[0],
                       vertical_exaggeration*(zhi-zlo)))
    ax.view_init(elev=30, azim=-120)
    ax.tick_params(labelsize=8)
    ax.set_facecolor("#eef0f2")
    fig.suptitle(title, fontsize=15, y=.975)
    summary = climate["summary"]
    period = "undefined" if summary["Tp_s"] is None else f"{summary['Tp_s']:.2f} s"
    minutes = (summary["analysis_end_s"]-summary["analysis_start_s"])/60
    fig.text(.5, .925, f"Domain Hm0 = {summary['Hm0_m']:.3f} m   |   Tp = {period}\n"
             f"Statistics: full {minutes:g} min at native resolution; sponge omitted",
             ha="center", va="top", fontsize=10)
    stamp = fig.text(.5, .865, "", ha="center", va="center", fontsize=11)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(scalar, cax=fig.add_axes([.87, .30, .025, .40]), extend="both")
    bar.set_label("Departure from local time mean (m)", fontsize=9)
    bar.ax.tick_params(labelsize=8)
    playback = source.dt/(duration/1000)
    dx = float(np.median(np.diff(source.x)))
    fig.text(.5, .065, f"Vertical exaggeration {vertical_exaggeration:g}x  |  Playback {playback:g}x\n"
             f"Source grid {dx:g} m; display stride {mesh_stride}  |  Fixed camera and scales",
             ha="center", fontsize=9)
    fig.text(.5, .015, f"{source.crs}; origin ({source.x[0]:.1f}, {source.y[0]:.1f}) m",
             ha="center", fontsize=8)
    images, expected_hashes, source_hashes = [], [], []
    palette = None
    partial = output.with_name(output.name+".partial")
    poster = preview.with_name(preview.name+".partial")
    try:
        for k, elapsed in enumerate(times):
            vertices[:, :, 2] = clip[k, j, i]
            surface.set_verts(vertices)
            surface.set_facecolor(cmap(norm(np.mean(clip[k, j, i]-mean[j, i], axis=1))))
            stamp.set_text(f"Recorded {clock_label(elapsed)}   |   Model {clock_label(elapsed+model_time_offset_s)}")
            fig.canvas.draw()
            rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
            if k == len(times)//2:
                rgb.save(poster, format="PNG")
            if palette is None:
                palette = rgb.quantize(colors=256, dither=Image.Dither.NONE)
            frame = rgb.quantize(palette=palette, dither=Image.Dither.NONE)
            expected_hashes.append(digest(frame.convert("RGB").tobytes()))
            source_hashes.append(digest(np.ascontiguousarray(clip[k, mask]).tobytes()))
            images.append(frame)
            rgb.close()
            if k % 40 == 0:
                print(f"Rendered {k+1}/{len(times)}", flush=True)
        images[0].save(partial, format="GIF", save_all=True, append_images=images[1:],
                       duration=duration, loop=0, disposal=2, optimize=False)
        with Image.open(partial) as decoded:
            if decoded.n_frames != len(times):
                raise ValueError("GIF encoder changed the requested frame count")
            durations = []
            for k, frame in enumerate(ImageSequence.Iterator(decoded)):
                durations.append(int(frame.info.get("duration", 0)))
                if frame.size != (pixels, pixels) or digest(frame.convert("RGB").tobytes()) != expected_hashes[k]:
                    raise ValueError(f"GIF readback differs from rendered frame {k}")
        if durations != [duration]*len(times):
            raise ValueError("GIF playback durations differ from the requested clock")
        os.replace(partial, output)
        os.replace(poster, preview)
    finally:
        plt.close(fig)
        for image in images:
            image.close()
        if palette is not None:
            palette.close()
        partial.unlink(missing_ok=True)
        poster.unlink(missing_ok=True)
    return dict(frames=len(times), distinct_surface_frames=len(set(source_hashes)),
        source_frame_sha256=source_hashes, decoded_frame_sha256=expected_hashes,
        pixels=[pixels, pixels], duration_ms_per_frame=duration,
        total_playback_seconds=len(times)*duration/1000, playback_speed=playback,
        mesh_stride=mesh_stride, rendered_faces=len(faces), vertical_exaggeration=vertical_exaggeration,
        camera=dict(elevation_deg=30, azimuth_deg=-120), color_limits_m=[-limit, limit],
        color_reference="Departure from full-statistics local temporal mean",
        physical_height_reference=source.datum, z_limits_m=[zlo, zhi],
        looping="Restart at first recorded frame; no invented transition",
        gif_bytes=output.stat().st_size, gif_sha256=digest(output.read_bytes()),
        preview_sha256=digest(preview.read_bytes()))


def create_gif(inputs: Sequence[str | Path] = (), *, manifest=None, variables=Variables(),
               start_s=None, end_s=None, stats_start_s=None, stats_end_s=None,
               fps=10., mesh_stride=3, vertical_exaggeration=200., pixels=800,
               output, report=None, climate_cache=None, title="Phase-resolved wave surface",
               model_time_offset_s=None) -> dict:
    started = time.monotonic()
    source = SurfaceSource(inputs, manifest=manifest, variables=variables)
    start_s = float(source.times[0]) if start_s is None else float(start_s)
    end_s = min(start_s+120, source.times[-1]) if end_s is None else float(end_s)
    movie_indices = source.select(start_s, end_s)
    analysis_indices = source.select(stats_start_s, stats_end_s)
    if len(movie_indices) < 2 or movie_indices[0] < analysis_indices[0] or movie_indices[-1] > analysis_indices[-1]:
        raise ValueError("The movie needs two or more frames within the climate window")
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".gif":
        raise ValueError("Output must have a .gif extension")
    report = Path(report).expanduser().resolve() if report else output.with_suffix(".json")
    climate_cache = Path(climate_cache).expanduser().resolve() if climate_cache else output.parent/"wave_climate.nc"
    preview = output.with_name(output.stem+"_preview.png")
    targets = [output, report, climate_cache, preview]
    if len(set(targets)) != len(targets) or set(targets)&set(source.paths) or (manifest and Path(manifest).resolve() in targets):
        raise ValueError("Input and output paths must be distinct")
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
    code_hash = digest(Path(__file__).read_bytes())
    fingerprint = digest(canonical(dict(source=source.fingerprint, code=code_hash,
        indices=[int(analysis_indices[0]), int(analysis_indices[-1])], estimator=VERSION)).encode())
    climate = load_climate(climate_cache, fingerprint)
    reused = climate is not None
    temporary_path = None
    with tempfile.TemporaryDirectory(prefix=".wave-surface-", dir=output.parent) as temporary:
        temporary_path = Path(temporary)
        if climate is None:
            import shutil
            needed = len(analysis_indices)*int(np.prod(source.shape))*source.cache_dtype.itemsize
            if shutil.disk_usage(temporary).free < needed*1.25+512*1024**2:
                raise ValueError("Insufficient temporary disk space for scalar-only climate analysis")
            cache = np.memmap(temporary_path/"eta.bin", mode="w+", dtype=source.cache_dtype,
                              shape=(len(analysis_indices), *source.shape))
            always = np.ones(source.shape, bool)
            any_valid = np.zeros(source.shape, bool)
            try:
                for offset, eta, valid in source.blocks(analysis_indices):
                    cache[offset:offset+len(eta)] = np.where(valid, eta, np.nan)
                    always &= valid.all(axis=0)
                    any_valid |= valid.any(axis=0)
                    print(f"Read scalar slab {offset+len(eta)}/{len(analysis_indices)}", flush=True)
                climate = climate_from_cache(cache, source, source.times[analysis_indices], always, any_valid)
                save_climate(climate_cache, source, climate, fingerprint)
                clip = np.array(cache[movie_indices-analysis_indices[0]], copy=True)
            finally:
                cache._mmap.close()
        else:
            clip = np.empty((len(movie_indices), *source.shape), dtype=source.cache_dtype)
            for offset, eta, valid in source.blocks(movie_indices):
                clip[offset:offset+len(eta)] = np.where(valid, eta, np.nan)
        offset = source.model_time_offset_s if model_time_offset_s is None else float(model_time_offset_s)
        source.verify_unchanged()
        rendered = render_movie(source, clip, source.times[movie_indices], climate, output, preview,
            fps=fps, mesh_stride=mesh_stride, vertical_exaggeration=vertical_exaggeration,
            pixels=pixels, title=title, model_time_offset_s=offset)
    try:
        import resource
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            peak_rss_kib /= 1024
    except ImportError:
        peak_rss_kib = None
    result = dict(passed=True, schema=VERSION, source=source.inspection(),
        code_sha256=code_hash, climate_fingerprint=fingerprint, climate_cache_reused=reused,
        climate=climate["summary"], movie=rendered,
        frame_times_s=source.times[movie_indices].tolist(), model_time_offset_s=offset,
        output=str(output), preview=str(preview), climate_cache=str(climate_cache),
        climate_cache_sha256=digest(climate_cache.read_bytes()),
        software_versions={name:version(name) for name in ("numpy", "scipy", "netCDF4", "matplotlib", "Pillow")},
        python_version=sys.version.split()[0],
        temporary_frames_cleaned=not temporary_path.exists(), wall_seconds=time.monotonic()-started,
        peak_rss_kib=peak_rss_kib, slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    write_json(report, result)
    return result


def inspect_inputs(inputs=(), *, manifest=None, variables=Variables()):
    return SurfaceSource(inputs, manifest=manifest, variables=variables).inspection()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "gif"):
        p = sub.add_parser(name)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--input", nargs="+", action="append")
        source.add_argument("--manifest")
        for field, default in vars(Variables()).items():
            p.add_argument("--"+field+"-var", default=default)
        p.add_argument("--report")
        if name == "gif":
            for flag in ("start-s", "end-s", "stats-start-s", "stats-end-s", "model-time-offset-s"):
                p.add_argument("--"+flag, type=float)
            p.add_argument("--fps", type=float, default=10.)
            p.add_argument("--mesh-stride", type=int, default=3)
            p.add_argument("--vertical-exaggeration", type=float, default=200.)
            p.add_argument("--pixels", type=int, default=800)
            p.add_argument("--title", default="Phase-resolved wave surface")
            p.add_argument("--climate-cache")
            p.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    inputs = [p for group in (args.pop("input") or []) for p in group]
    variables = Variables(**{name:args.pop(name+"_var") for name in vars(Variables())})
    if command == "inspect":
        report = args.pop("report")
        result = inspect_inputs(inputs, variables=variables, **args)
        if report:
            write_json(Path(report), result)
        print(json.dumps(result, indent=2))
    else:
        result = create_gif(inputs, variables=variables, **args)
        print(json.dumps(dict(passed=result["passed"], output=result["output"],
            climate=result["climate"], frames=result["movie"]["frames"],
            wall_seconds=result["wall_seconds"]), indent=2))


if __name__ == "__main__":
    main()
