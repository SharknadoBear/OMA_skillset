#!/usr/bin/env python3
"""Independent wave-energy, phase, geometry and decoded-GIF checks."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from netCDF4 import Dataset
from wave_surface_movie import SurfaceSource, climate_from_cache, create_gif, face_indices


def fixture(path, *, base=7., amplitude=.25, x=None, y=None, sponge=False, hole=False, datum="test datum"):
    x = np.linspace(0, 160, 17) if x is None else np.asarray(x, dtype=float)
    y = np.linspace(0, 80, 9) if y is None else np.asarray(y, dtype=float)
    t = np.arange(256)*.5
    a = np.broadcast_to(np.asarray(amplitude), (len(y), len(x)))
    phase = 2*np.pi*x/(x[-1]-x[0])
    eta = base+a[None, :, :]*np.cos(2*np.pi*t[:, None, None]/8-phase[None, None, :])
    wet = np.ones(eta.shape, "u1")
    if hole:
        wet[:, 3:5, 5:7] = 0
        wet[5, 1, 1] = 0
    with Dataset(path, "w") as nc:
        for name, n in [("time", len(t)), ("y", len(y)), ("x", len(x))]:
            nc.createDimension(name, n)
        nc.vertical_datum = datum
        for name, dims, data, units in [
            ("time", ("time",), t, "s"), ("x", ("x",), x, "m"), ("y", ("y",), y, "m"),
            ("eta", ("time", "y", "x"), eta, "m")]:
            v = nc.createVariable(name, "f8", dims, zlib=True)
            v[:] = data
            v.units = units
        nc.createVariable("wet", "u1", ("time", "y", "x"), zlib=True)[:] = wet
        b = nc.createVariable("boundary_sponge", "u1", ("y", "x"))
        b[:] = 0
        if sponge:
            b[:, 0] = 1
    return eta, x, y


def analyze(*paths):
    source = SurfaceSource(paths)
    indices = source.select(None, None)
    data = np.empty((len(indices), *source.shape))
    always = np.ones(source.shape, bool)
    any_valid = np.zeros(source.shape, bool)
    for offset, eta, valid in source.blocks(indices):
        data[offset:offset+len(eta)] = np.where(valid, eta, np.nan)
        always &= valid.all(axis=0)
        any_valid |= valid.any(axis=0)
    return climate_from_cache(data, source, source.times, always, any_valid)


def rejects(function):
    try:
        function()
    except (ValueError, KeyError):
        return
    raise AssertionError("Invalid input was accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="wave-surface-test-") as directory:
        root = Path(directory)
        plane = root/"plane.nc"
        eta, x, y = fixture(plane)
        result = analyze(plane)
        expected = 2*np.sqrt(2)*.25
        assert abs(result["summary"]["Hm0_m"]-expected) < 1e-10
        assert result["summary"]["Tp_s"] == 8.
        domain_signal = np.trapezoid(np.trapezoid(eta, x=x, axis=2), x=y, axis=1)/(160*80)
        assert np.std(domain_signal) < 1e-12 and result["summary"]["Hm0_m"] > .7
        shifted = root/"shifted.nc"
        fixture(shifted, base=12345.)
        assert abs(analyze(shifted)["summary"]["Hm0_m"]-expected) < 1e-10
        weighted = root/"weighted.nc"
        fixture(weighted, x=[0, 10, 30], y=[0, 10], amplitude=[.1, .2, .3])
        theoretical_m0 = (5*.1**2+15*.2**2+10*.3**2)/30/2
        assert abs(analyze(weighted)["summary"]["m0_m2"]-theoretical_m0) < 1e-12
        masked = root/"masked.nc"
        amplitudes = np.full((9, 17), .25); amplitudes[:, 0] = 10.
        fixture(masked, amplitude=amplitudes, sponge=True, hole=True)
        masked_result = analyze(masked)
        assert abs(masked_result["summary"]["Hm0_m"]-expected) < 1e-10
        assert masked_result["summary"]["consistently_wet_area_fraction"] < 1
        mask = np.ones((9, 9), bool); mask[2, 2] = False
        faces = face_indices(mask, 4)
        assert all(mask[j.min():j.max()+1, i.min():i.max()+1].all()
                   for j, i in zip(faces[:, :, 0], faces[:, :, 1]))
        flat = root/"flat.nc"; fixture(flat, amplitude=0.)
        flat_result = analyze(flat)
        assert flat_result["summary"]["Hm0_m"] == 0 and flat_result["summary"]["Tp_s"] is None
        duplicate = root/"duplicate.nc"; fixture(duplicate)
        duplicate_source = SurfaceSource([plane, duplicate])
        assert len(duplicate_source.times) == 256 and duplicate_source.duplicates_removed == 256
        conflict = root/"conflict.nc"; fixture(conflict, base=7.1)
        rejects(lambda: SurfaceSource([plane, conflict]))
        geometry = root/"geometry.nc"; fixture(geometry, x=x+1)
        rejects(lambda: SurfaceSource([plane, geometry]))
        datum = root/"datum.nc"; fixture(datum, datum="another datum")
        rejects(lambda: SurfaceSource([plane, datum]))
        gaps = root/"gaps.nc"; fixture(gaps)
        with Dataset(gaps, "r+") as nc:
            nc["time"][8:] = nc["time"][8:]+.5
        rejects(lambda: SurfaceSource([gaps]))
        cache = root/"climate.nc"
        first = create_gif([plane], start_s=4, end_s=8, fps=10, mesh_stride=2,
            vertical_exaggeration=20, pixels=320, output=root/"first.gif", climate_cache=cache)
        second = create_gif([plane], start_s=8, end_s=12, fps=10, mesh_stride=1,
            vertical_exaggeration=200, pixels=320, output=root/"second.gif", climate_cache=cache)
        assert first["movie"]["frames"] == 9 and second["climate_cache_reused"]
        assert first["climate"] == second["climate"]
        assert first["temporary_frames_cleaned"] and second["temporary_frames_cleaned"]
        assert first["movie"]["distinct_surface_frames"] > 1
        assert first["movie"]["total_playback_seconds"] == .9
        report = dict(passed=True, analytical_Hm0_m=expected,
            measured_Hm0_m=result["summary"]["Hm0_m"], measured_Tp_s=result["summary"]["Tp_s"],
            tests=["traveling wave", "phase cancellation", "datum shift", "unequal area",
                   "land and sponge", "transient wet point", "coarse land bridge", "flat sea",
                   "identical/conflicting duplicates", "geometry/datum drift", "time gap",
                   "GIF pixel/frame/duration readback", "exaggeration/stride invariance", "climate cache", "temporary cleanup"])
    if args.output:
        path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
