"""Bind a reviewed GloFAS v4 river cell and reconstruct daily-volume-conserving inflow."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np

SCHEMA = "glofas_daily_discharge_v1"
DAY = 86400


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read_cell(path, latitude, longitude):
    with netCDF4.Dataset(path) as ds:
        q = ds["dis24"]
        clock = ds["valid_time"] if "valid_time" in ds.variables else ds["time"]
        if q.units.replace(" ", "") not in {"m**3s**-1", "m^3s^-1", "m3s-1", "m3/s"}:
            raise ValueError(f"{path}: expected discharge in m3/s, got {q.units}")
        indices = {}
        for axis, point in (("latitude", latitude), ("longitude", longitude)):
            coord = ds[axis]
            if len(coord.dimensions) != 1:
                raise ValueError(f"{path}: expected one-dimensional {axis}")
            delta = np.ma.asarray(coord[:], dtype=float) - point
            if axis == "longitude":
                delta = (delta + 180) % 360 - 180
            matches = np.flatnonzero(np.ma.filled(abs(delta) < 1e-5, False))
            if len(matches) != 1:
                raise ValueError(f"{path}: expected one exact {axis} coordinate for the reviewed reach")
            indices[coord.dimensions[0]] = int(matches[0])
        if len(clock.dimensions) != 1 or set(q.dimensions) != set(indices) | set(clock.dimensions) or q.ndim != 3:
            raise ValueError(f"{path}: unsupported dis24 dimensions {q.dimensions}")
        flow = q[tuple(indices.get(axis, slice(None)) for axis in q.dimensions)]
        dates = netCDF4.num2date(clock[:], clock.units, calendar=getattr(clock, "calendar", "standard"),
                                 only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        if np.ma.is_masked(flow) or not np.isfinite(flow).all() or (flow < 0).any():
            raise ValueError(f"{path}: missing or invalid river discharge at selected cell")
        for date, value in zip(dates, flow):
            if date.hour or date.minute or date.second or date.microsecond:
                raise ValueError(f"{path}: daily mean must end at UTC midnight")
            yield int(datetime(date.year, date.month, date.day, tzinfo=timezone.utc).timestamp()), float(value)


def daily_records(manifest, folder):
    if not manifest["reach_id"].strip() or not manifest["reach_evidence"].strip():
        raise ValueError("identify the reach and document its catchment match to the cutoff")
    records = {}
    for item in manifest["files"]:
        path = folder / item["path"]
        if file_hash(path) != item["sha256"]:
            raise ValueError(f"GloFAS source hash mismatch: {path}")
        for end, value in read_cell(path, manifest["latitude"], manifest["longitude"]):
            if end in records and records[end] != value:
                raise ValueError("conflicting daily discharge in overlapping source files")
            records[end] = value
    if not records:
        raise ValueError("no GloFAS discharge records")
    return records


def series(manifest, folder, start, end, step):
    records = daily_records(manifest, folder)
    if step <= 0 or end <= start or (end-start) % step:
        raise ValueError("run endpoints must align with the forcing cadence")
    first = start // DAY * DAY
    last = (end-1) // DAY * DAY
    knots, values = [], []
    daily_volume = 0.
    for day in range(first, last + 1, DAY):
        if day + DAY not in records:
            raise ValueError("missing GloFAS day inside the run")
        mean = records[day + DAY]
        left = min(mean, records.get(day, mean))
        right = min(mean, records.get(day + 2*DAY, mean))
        # One-hour linear shoulders join successive days without altering either daily integral.
        shoulder = 3600
        plateau = (DAY * mean - shoulder * (left + right) / 2) / (DAY - shoulder)
        x = np.array([day, day+shoulder, day+DAY-shoulder, day+DAY])
        y = [left, plateau, plateau, right]
        lo, hi = max(start, day), min(end, day+DAY)
        if lo == day and hi == day+DAY:
            daily_volume += DAY * mean
        else:
            cut = np.r_[lo, x[(x > lo) & (x < hi)], hi]
            q = np.interp(cut, x, y)
            daily_volume += float(np.sum(np.diff(cut) * (q[1:]+q[:-1]) / 2))
        knots.extend(x if not knots else x[1:])
        values.extend(y if not values else y[1:])
    mids = np.asarray(knots)
    if np.any((mids[(mids > start) & (mids < end)] - start) % step):
        raise ValueError("forcing cadence must resolve each GloFAS reconstruction breakpoint")
    grid = np.arange(start, end + 1, step, dtype=np.int64)
    return grid, np.interp(grid, knots, values), daily_volume, manifest


def bind(paths, reach, evidence, lat, lon, output):
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("supply latitude and longitude in geographic degrees")
    manifest = dict(schema=SCHEMA, provider="glofas", reach_id=reach, reach_evidence=evidence,
                    latitude=lat, longitude=lon, variable="dis24", units="m3/s", files=[])
    for path in paths:
        path = path.resolve(strict=True)
        try:
            name = os.path.relpath(path, output.parent.resolve())
        except ValueError:  # Windows volumes may differ.
            name = str(path)
        manifest["files"].append(dict(path=Path(name).as_posix(), sha256=file_hash(path)))
    daily_records(manifest, output.parent)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netcdf", nargs="+", type=Path, required=True)
    p.add_argument("--reach-id", required=True)
    p.add_argument("--reach-evidence", required=True)
    p.add_argument("--latitude", type=float, required=True)
    p.add_argument("--longitude", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    bind(a.netcdf, a.reach_id, a.reach_evidence, a.latitude, a.longitude, a.output)
