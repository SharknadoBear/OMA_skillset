#!/usr/bin/env python3
"""Pack a native elevation clip and verified full-window climate for GPU rendering."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from netCDF4 import Dataset

from wave_surface_movie import SurfaceSource, canonical, digest, load_climate, write_json


def prepare_scene(*, output, analysis_report, climate_cache, inputs=(), manifest=None,
                  start_s=1800., end_s=1920.):
    started = time.monotonic()
    source = SurfaceSource(inputs, manifest=manifest)
    report_path, climate_path = Path(analysis_report).resolve(), Path(climate_cache).resolve()
    qa = json.loads(report_path.read_text())
    if not qa.get('passed') or qa['source']['source_fingerprint'] != source.fingerprint:
        raise ValueError('Analysis report does not describe these immutable source files')
    if digest(climate_path.read_bytes()) != qa['climate_cache_sha256']:
        raise ValueError('Climate file differs from the verified analysis report')
    climate = load_climate(climate_path, qa['climate_fingerprint'])
    if climate is None or climate['summary'] != qa['climate']:
        raise ValueError('Climate identity or summary differs from the report')
    indices = source.select(start_s, end_s)
    summary = climate['summary']
    if len(indices) < 2 or source.times[indices[0]] < summary['analysis_start_s'] or source.times[indices[-1]] > summary['analysis_end_s']:
        raise ValueError('The selected clip must lie inside the climate window')
    output = Path(output).resolve()
    if output in set(source.paths) | {report_path, climate_path} or (manifest and output == Path(manifest).resolve()):
        raise ValueError('Scene output must be separate from inputs')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_name(output.name+'.partial')
    provenance = dict(source=source.inspection(), analysis_report_sha256=digest(report_path.read_bytes()),
        climate_file_sha256=qa['climate_cache_sha256'], climate_fingerprint=qa['climate_fingerprint'],
        analysis_code_sha256=qa['code_sha256'], preparation_code_sha256=digest(Path(__file__).read_bytes()))
    try:
        with Dataset(partial, 'w') as nc:
            nc.schema = 'wave_ocean_scene_v1'
            nc.climate_json = canonical(summary)
            nc.provenance_json = canonical(provenance)
            nc.vertical_datum = source.datum
            nc.horizontal_reference_system = source.crs
            nc.model_time_offset_s = qa['model_time_offset_s']
            for name, size in [('time', len(indices)), ('y', source.shape[0]), ('x', source.shape[1])]:
                nc.createDimension(name, size)
            for name, dims, data, units in [
                ('time', ('time',), source.times[indices], 's'),
                ('x', ('x',), source.x, 'm'), ('y', ('y',), source.y, 'm'),
                ('mean_eta', ('y', 'x'), climate['mean'], 'm')]:
                var = nc.createVariable(name, 'f8', dims, zlib=True, complevel=1)
                var[:] = data
                var.units = units
            nc['time'].long_name = 'Recorded elapsed time in the original post-spin-up dataset'
            nc.createVariable('wet', 'u1', ('y', 'x'), zlib=True)[:] = climate['mask']
            elevation = nc.createVariable('eta', source.cache_dtype, ('time', 'y', 'x'),
                zlib=True, complevel=1, chunksizes=(1, *source.shape))
            elevation.units, elevation.positive = 'm', 'up'
            frame_hashes = []
            for offset, eta, valid in source.blocks(indices):
                if not valid[:, climate['mask']].all():
                    raise ValueError('The clip contains unavailable climate-domain values')
                elevation[offset:offset+len(eta)] = np.where(valid, eta, np.nan)
                frame_hashes.extend(digest(np.ascontiguousarray(frame[climate['mask']]).tobytes()) for frame in eta)
            nc.source_frame_sha256_json = canonical(frame_hashes)
        source.verify_unchanged()
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    result = dict(passed=True, output=str(output), scene_sha256=digest(output.read_bytes()),
        bytes=output.stat().st_size, frames=len(indices), climate=summary,
        recorded_clip_s=[float(source.times[indices[0]]), float(source.times[indices[-1]])],
        source_frame_sha256=frame_hashes, provenance=provenance,
        wall_seconds=time.monotonic()-started, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    write_json(output.with_suffix('.json'), result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_mutually_exclusive_group(required=True)
    s.add_argument('--manifest')
    s.add_argument('--input', action='append', nargs='+')
    p.add_argument('--analysis-report', required=True)
    p.add_argument('--climate-cache', required=True)
    p.add_argument('--start-s', type=float, required=True)
    p.add_argument('--end-s', type=float, required=True)
    p.add_argument('--output', required=True)
    args = vars(p.parse_args())
    args['inputs'] = [f for group in (args.pop('input') or []) for f in group]
    result = prepare_scene(**args)
    print(json.dumps({k: result[k] for k in ('passed', 'output', 'bytes', 'frames', 'wall_seconds')}, indent=2))


if __name__ == '__main__':
    main()
