#!/usr/bin/env python3
"""Check portable-scene identity, geometric normals and optical-only styling."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from netCDF4 import Dataset

from ocean_surface_movie import mesh_normals, render_scene, unit
from prepare_ocean_scene import prepare_scene
from selftest_wave_surface_movie import analyze, fixture, rejects
from wave_surface_movie import SurfaceSource, digest, save_climate, write_json
from ocean_topview import visible_footprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ocean-material-test-') as directory:
        root = Path(directory)
        input_path = root/'source.nc'
        original, _, _ = fixture(input_path)
        source = SurfaceSource([input_path])
        climate = analyze(input_path)
        cache = root/'climate.nc'
        save_climate(cache, source, climate, 'selftest-analytic')
        report_path = root/'analysis.json'
        report = dict(passed=True, source=source.inspection(), climate=climate['summary'],
            climate_cache_sha256=digest(cache.read_bytes()), climate_fingerprint='selftest-analytic',
            code_sha256=digest(Path(__file__).read_bytes()), model_time_offset_s=1200.)
        write_json(report_path, report)
        scene = root/'scene.nc'
        prepared = prepare_scene(inputs=[input_path], output=scene, analysis_report=report_path,
            climate_cache=cache, start_s=4, end_s=8)
        assert prepared['frames'] == 9
        with Dataset(scene) as nc:
            assert np.array_equal(nc['eta'][:], original[8:17])
            assert np.array_equal(nc['time'][:], np.arange(4, 8.5, .5))
        report['source']['source_fingerprint'] = 'wrong source'
        write_json(root/'wrong.json', report)
        rejects(lambda: prepare_scene(inputs=[input_path], output=root/'wrong.nc',
            analysis_report=root/'wrong.json', climate_cache=cache, start_s=4, end_s=8))
        positions = np.array([[0, 0, 0], [2, 0, .2], [2, 3, -.4], [0, 3, -.6]])
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        normals = mesh_normals(positions, triangles)
        assert np.allclose(normals, unit([-.1, .2, 1]), rtol=1e-6, atol=1e-6)
        first = render_scene(scene, root/'physical.gif', width=480, height=320,
            view='overview', vertical_exaggeration=1, material_ripples=0)
        styled = render_scene(scene, root/'styled.gif', width=480, height=320,
            view='overview', vertical_exaggeration=4, material_ripples=.018,
            water_color='#163b58', mp4=False)
        assert first['climate'] == styled['climate'] == climate['summary']
        assert first['source_frame_sha256'] == styled['source_frame_sha256'] == prepared['source_frame_sha256']
        assert first['gif_sha256'] != styled['gif_sha256']
        assert first['frames'] == styled['frames'] == 9
        assert first['mp4_readback']['frames'] == 9
        assert first['pixels'] == [720, 320] and first['main_view_pixels'] == [480, 320]
        for movie in (first, styled):
            sidebar = movie['top_view']
            assert sidebar['enabled']
            assert sidebar['source_frame_sha256'] == movie['source_frame_sha256']
            assert sidebar['frame_times_s'] == movie['frame_times_s']
            expected = [digest(np.ascontiguousarray(frame-climate['mean']).tobytes()) for frame in original[8:17]]
            assert sidebar['anomaly_frame_sha256'] == expected
            assert len(set(sidebar['anomaly_frame_sha256'])) > 1
            corners = visible_footprint(movie['camera']['matrix'], 480, 320)
            homogeneous = np.column_stack((corners, np.zeros(4), np.ones(4)))
            projected = np.asarray(movie['camera']['matrix']) @ homogeneous.T
            ndc = (projected[:2]/projected[3]).T
            assert np.allclose(ndc, [[-1,-.775],[1,-.775],[1,.6875],[-1,.6875]])
        assert first['top_view']['color_limits_m'] == styled['top_view']['color_limits_m']
        standalone = render_scene(scene, root/'standalone.gif', width=480, height=320,
            view='overview', top_view=False, frames=2, mp4=False)
        assert standalone['pixels'] == [480,320] and not standalone['top_view']['enabled']
        assert first['playback_speed'] == styled['playback_speed'] == 5
        assert not first['material_displaces_geometry'] and not styled['material_displaces_geometry']
        with Dataset(scene, 'r+') as nc:
            nc['eta'][0, 0, 0] += .1
        rejects(lambda: render_scene(scene, root/'tampered.gif', width=480, height=320, view='overview'))
        result = dict(passed=True, tests=['Native clip/time preservation', 'Wrong analysis identity rejection',
            'Analytic plane normals', 'GIF all-frame readback', 'MP4 frame/clock/pixel readback',
            'Color/exaggeration/material preserve climate and source hashes', 'Tampered elevation rejection',
            'Same source frame and clock in both panels', 'Top-view anomaly values and fixed scale',
            'Camera footprint round-trip projection', 'Optional standalone layout'],
            gpu=first['gpu'])
    if args.output:
        write_json(Path(args.output), result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
