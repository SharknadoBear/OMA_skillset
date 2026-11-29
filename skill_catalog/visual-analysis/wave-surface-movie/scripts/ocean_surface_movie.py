#!/usr/bin/env python3
"""Render an ocean-lit SWASH surface with native geometry and smooth normals."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from netCDF4 import Dataset
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from scipy.ndimage import distance_transform_edt

from wave_surface_movie import clock_label, digest, face_indices, values, write_json
from ocean_topview import TopView


VERTEX = '''#version 330
uniform mat4 mvp;
in vec3 in_position;
in vec3 in_normal;
out vec3 world;
out vec3 normal;
void main() {
    world = in_position;
    normal = in_normal;
    gl_Position = mvp * vec4(in_position, 1.0);
}
'''

FRAGMENT = '''#version 330
uniform vec3 eye;
uniform vec3 sun;
uniform vec3 view_direction;
uniform vec3 water_color;
uniform float sun_strength;
uniform float material_ripples;
uniform float material_time;
uniform vec3 sky_horizon;
uniform vec3 sky_zenith;
uniform int orthographic;
in vec3 world;
in vec3 normal;
out vec4 color;
const float PI = 3.14159265359;
vec3 sky(vec3 r) {
    float h = clamp(r.z, 0.0, 1.0);
    return mix(sky_horizon, sky_zenith, pow(h, 0.45));
}
void main() {
    vec3 N = normalize(normal);
    // Optional optical material only: never displace source geometry.
    vec2 ripple = vec2(0.0);
    for (int k=0; k<8; ++k) {
        float q = float(k);
        float angle = q*2.39996323;
        vec2 direction = vec2(cos(angle),sin(angle));
        float wavelength = 1.8+q*0.57;
        float phase = dot(world.xy,direction)*(2.0*PI/wavelength)-material_time*(0.25+q*0.047)+q*1.71;
        float antialias = 1.0-smoothstep(0.9,2.5,fwidth(phase));
        ripple += direction*cos(phase)*antialias/(1.0+q*0.25);
    }
    N = normalize(N+vec3(ripple*material_ripples,0.0));
    vec3 V = orthographic == 1 ? normalize(view_direction) : normalize(eye-world);
    if (dot(N,V) < 0.0) N = -N;
    vec3 L = normalize(sun);
    vec3 H = normalize(V+L);
    float nv = max(dot(N,V), 0.001);
    float nl = max(dot(N,L), 0.0);
    float nh = max(dot(N,H), 0.0);
    float vh = max(dot(V,H), 0.0);
    float f0 = 0.02037; // ((1.333-1)/(1.333+1))^2
    float fresnel = f0+(1.0-f0)*pow(1.0-nv, 5.0);
    vec3 reflected = sky(reflect(-V,N));
    vec3 body = water_color*(0.65+0.35*nl);
    float alpha = 0.008;
    float a2 = alpha*alpha;
    float denominator = nh*nh*(a2-1.0)+1.0;
    float D = a2/(PI*denominator*denominator);
    float Gv = 2.0*nv/(nv+sqrt(a2+(1.0-a2)*nv*nv));
    float Gl = 2.0*nl/(nl+sqrt(a2+(1.0-a2)*nl*nl));
    float F = f0+(1.0-f0)*pow(1.0-vh, 5.0);
    float specular = D*Gv*Gl*F/max(4.0*nv*nl, 0.001);
    vec3 linear = mix(body, reflected, fresnel)+vec3(1.0,0.91,0.76)*specular*nl*sun_strength;
    // Display tone mapping only. There is no procedural wave/foam texture.
    vec3 mapped = 1.0-exp(-linear*1.7);
    color = vec4(pow(mapped, vec3(1.0/2.2)), 1.0);
}
'''


def unit(vector):
    vector = np.asarray(vector, dtype='f8')
    return vector/np.linalg.norm(vector)


def look_at(eye, target):
    forward = unit(np.asarray(target)-eye)
    side = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(side, forward)
    result = np.eye(4)
    result[:3, :3] = np.stack((side, up, -forward))
    result[:3, 3] = -result[:3, :3] @ eye
    return result


def perspective(width, height, distance, near=.1, far=20000.):
    result = np.zeros((4, 4))
    result[0, 0], result[1, 1] = 2*distance/width, 2*distance/height
    result[2, 2], result[2, 3] = -(far+near)/(far-near), -2*far*near/(far-near)
    result[3, 2] = -1
    return result


def mesh_normals(positions, triangles):
    """Area-weighted normals from the same triangles that are actually drawn."""
    points = positions[triangles]
    cross = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    index = triangles.ravel()
    normals = np.stack([np.bincount(index, weights=np.repeat(cross[:, d], 3),
                                   minlength=len(positions)) for d in range(3)], axis=1)
    length = np.linalg.norm(normals, axis=1)
    normals[length > 0] /= length[length > 0, None]
    normals[length == 0] = [0, 0, 1]
    return normals.astype('f4')


def camera_for(x, y, wet, aspect, view):
    span = max(np.ptp(x), np.ptp(y))
    if view == 'overview':
        target = np.array([.5*(x[0]+x[-1]), .5*(y[0]+y[-1]), 0.])
        height = max(np.ptp(x)/aspect, np.ptp(y)*.8)*1.5
        distance = span*1.5
    else:
        dy, dx = float(np.min(np.diff(y))), float(np.min(np.diff(x)))
        distance_field = distance_transform_edt(np.pad(wet, 1), sampling=(dy, dx))[1:-1, 1:-1]
        j, i = np.unravel_index(np.argmax(distance_field), wet.shape)
        radius = float(distance_field[j, i])
        if radius < 4*max(dx, dy):
            raise ValueError('No sufficiently large wet patch for an ocean detail view')
        target = np.array([x[i], y[j], 0.])
        # The projected rectangle fits inside the largest native all-wet circle.
        height = radius*.40
        distance = span
    direction = unit([.10, -1., .65 if view == 'overview' else .23])
    eye = target+direction*distance
    projection = perspective(height*aspect, height, distance)
    matrix = projection @ look_at(eye, target)
    return dict(eye=eye, target=target, matrix=matrix, direction=direction,
                footprint_width_m=height*aspect, projected_height_m=height)


def font(size, bold=False):
    import matplotlib.font_manager as fm
    return ImageFont.truetype(fm.findfont(fm.FontProperties(family='DejaVu Sans',
        weight='bold' if bold else 'normal')), size)


def annotate(image, *, elapsed, offset, summary, fps, dt, exaggeration, view, title, material_ripples):
    w, h = image.size
    factor = w/960
    layer = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(layer)
    pad = int(24*factor)
    draw.rectangle((0, 0, w, int(100*factor)), fill=(4, 18, 26, 225))
    draw.text((pad, int(18*factor)), title, font=font(int(23*factor), True), fill='#f2f7f8')
    draw.text((pad, int(57*factor)),
        f"Recorded {clock_label(elapsed)}   |   Model {clock_label(elapsed+offset)}   |   {dt*fps:g}x playback",
        font=font(int(15*factor)), fill='#c5d9df')
    draw.rectangle((0, h-int(73*factor), w, h), fill=(4, 18, 26, 225))
    tp = 'undefined' if summary['Tp_s'] is None else f"{summary['Tp_s']:.2f} s"
    draw.text((pad, h-int(59*factor)), f"Domain Hm0 {summary['Hm0_m']:.3f} m    |    Tp {tp}",
              font=font(int(18*factor), True), fill='#f2f7f8')
    scale = 'True vertical scale 1x' if exaggeration == 1 else f'Vertical exaggeration {exaggeration:g}x'
    material = 'Cosmetic fine-ripple lighting' if material_ripples else 'Native grid / smooth lighting'
    minutes = (summary['analysis_end_s']-summary['analysis_start_s'])/60
    draw.text((pad, h-int(29*factor)),
        f"{scale}   |   {material}   |   {view} view   |   Climate: {minutes:g} min",
        font=font(int(12*factor)), fill='#c5d9df')
    composed = Image.alpha_composite(image.convert('RGBA'), layer).convert('RGB')
    layer.close()
    return composed


def render_scene(scene, output, *, fps=10., width=960, height=640, view='detail',
                 vertical_exaggeration=1., title='PHASE-RESOLVED OCEAN SURFACE',
                 start_frame=0, frames=None, mp4=True, water_color=None, sun_strength=.08,
                 material_ripples=0., palette='blue-green', top_view=True):
    import moderngl
    started = time.monotonic()
    scene, output = Path(scene).resolve(), Path(output).resolve()
    if output.suffix.lower() != '.gif' or output == scene:
        raise ValueError('Choose a separate .gif output')
    if width < 480 or height < 320 or width % 2 or height % 2:
        raise ValueError('Use even pixel dimensions of at least 480x320')
    if not math.isfinite(vertical_exaggeration) or vertical_exaggeration <= 0:
        raise ValueError('Vertical exaggeration must be finite and positive')
    palettes = {
        'blue-green': ('#0f4050', (.12,.38,.58), (.015,.09,.25)),
        'deep-blue': ('#123855', (.08,.26,.54), (.008,.045,.18)),
    }
    if palette not in palettes:
        raise ValueError('Choose the blue-green or deep-blue palette')
    default_water, sky_horizon, sky_zenith = palettes[palette]
    water_color = water_color or default_water
    if len(water_color) != 7 or not water_color.startswith('#'):
        raise ValueError('Water color must be #RRGGBB')
    water_linear = tuple((int(water_color[k:k+2], 16)/255)**2.2 for k in (1, 3, 5))
    if not math.isfinite(sun_strength) or sun_strength < 0:
        raise ValueError('Sun strength must be finite and nonnegative')
    if not math.isfinite(material_ripples) or not 0 <= material_ripples <= .1:
        raise ValueError('Material ripple strength must lie in [0, 0.1]; 0 uses resolved slopes only')
    duration = round(1000/fps/10)*10 if math.isfinite(fps) and fps > 0 else 0
    if duration < 10 or not math.isclose(1000/duration, fps):
        raise ValueError('FPS must be represented exactly by the GIF centisecond clock')
    output.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(scene) as nc:
        if getattr(nc, 'schema', '') != 'wave_ocean_scene_v1':
            raise ValueError('Prepare a verified wave_ocean_scene_v1 first')
        x, y = values(nc['x']), values(nc['y'])
        wet = np.asarray(nc['wet'][:], dtype=bool)
        mean = values(nc['mean_eta']) if top_view else None
        summary = json.loads(nc.climate_json)
        times_all = values(nc['time'])
        offset, datum = float(nc.model_time_offset_s), str(nc.vertical_datum)
        hashes_all = json.loads(nc.source_frame_sha256_json)
        provenance = json.loads(nc.provenance_json)
        if start_frame < 0:
            raise ValueError('Start frame must be nonnegative')
        stop = len(times_all) if frames is None else min(start_frame+frames, len(times_all))
        selected = np.arange(start_frame, stop)
        if len(selected) < 2:
            raise ValueError('Choose at least two frames')
        times = times_all[selected]
        dt = float(np.median(np.diff(times_all)))
        if not np.allclose(np.diff(times_all), dt):
            raise ValueError('The prepared scene has irregular times')
        eta = np.asarray(nc['eta'][start_frame:stop])
        if not np.isfinite(eta[:, wet]).all():
            raise ValueError('Unavailable water values')
        actual_hashes = [digest(np.ascontiguousarray(frame[wet]).tobytes()) for frame in eta]
        if actual_hashes != [hashes_all[k] for k in selected]:
            raise ValueError('Prepared elevation values differ from their source frame hashes')
    horizontal_origin = [.5*(x[0]+x[-1]), .5*(y[0]+y[-1])]
    x = x-horizontal_origin[0]
    y = y-horizontal_origin[1]
    camera = camera_for(x, y, wet, width/height, view)
    sidebar_width = max(240, 2*round(width*5/24)) if top_view else 0
    output_width = width+sidebar_width
    sidebar = TopView(x=x+horizontal_origin[0], y=y+horizontal_origin[1], wet=wet,
        mean=mean, clip=eta, camera=camera, main_width=width, height=height,
        width=sidebar_width) if top_view else None
    faces = face_indices(wet, 1)
    quads = faces[:, :, 0]*len(x)+faces[:, :, 1]
    triangles = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])).astype('u4')
    xx, yy = np.meshgrid(x, y)
    vertices = np.zeros((len(x)*len(y), 6), dtype='f4')
    vertices[:, :2] = np.stack((xx.ravel(), yy.ravel()), axis=1)
    ctx = moderngl.create_standalone_context(require=330)
    gpu = {k:ctx.info[k] for k in ('GL_VENDOR', 'GL_RENDERER', 'GL_VERSION')}
    program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
    program['mvp'].write(np.asarray(camera['matrix'], dtype='f4').T.tobytes())
    program['eye'].value = tuple(camera['eye'])
    program['view_direction'].value = tuple(camera['direction'])
    program['orthographic'].value = 0
    # Fixed daytime illumination; it represents a visualization light, not observed irradiance.
    program['sun'].value = tuple(unit([-.12, 1., .35]))
    program['water_color'].value = water_linear
    program['sun_strength'].value = sun_strength
    program['material_ripples'].value = material_ripples
    program['sky_horizon'].value = sky_horizon
    program['sky_zenith'].value = sky_zenith
    buffer = ctx.buffer(reserve=vertices.nbytes, dynamic=True)
    index_buffer = ctx.buffer(triangles.tobytes())
    mesh = ctx.vertex_array(program, [(buffer, '3f 3f', 'in_position', 'in_normal')], index_buffer)
    size = (width*2, height*2)
    color_buffer = ctx.renderbuffer(size, components=3)
    depth_buffer = ctx.depth_renderbuffer(size)
    framebuffer = ctx.framebuffer([color_buffer], depth_buffer)
    framebuffer.use()
    ctx.enable(moderngl.DEPTH_TEST)
    images, rendered_hashes = [], []
    writer = None
    movie_path = output.with_suffix('.mp4')
    movie_partial = output.with_name(output.stem+'.partial.mp4')
    gif_partial = output.with_name(output.stem+'.partial.gif')
    try:
        if mp4:
            import imageio_ffmpeg
            writer = imageio_ffmpeg.write_frames(str(movie_partial), (output_width, height), fps=fps,
                codec='libx264', pix_fmt_out='yuv420p', macro_block_size=1,
                output_params=['-crf', '18', '-preset', 'medium', '-movflags', '+faststart'])
            writer.send(None)
        for k, elapsed in enumerate(times):
            vertices[:, 2] = np.where(wet.ravel(), eta[k].ravel()-summary['mean_eta_m'], 0)*vertical_exaggeration
            vertices[:, 3:] = mesh_normals(vertices[:, :3], triangles)
            program['material_time'].value = float(elapsed)
            buffer.write(vertices.tobytes())
            framebuffer.clear(.60, .70, .73, 1.)
            mesh.render(moderngl.TRIANGLES)
            rgb = Image.frombytes('RGB', size, framebuffer.read(components=3, alignment=1))
            rgb = rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((width, height), Image.Resampling.LANCZOS)
            frame = annotate(rgb, elapsed=elapsed, offset=offset, summary=summary,
                fps=fps, dt=dt, exaggeration=vertical_exaggeration, view=view, title=title,
                material_ripples=material_ripples)
            rgb.close()
            if sidebar:
                panel = sidebar.render(eta[k], elapsed)
                combined = Image.new('RGB', (output_width, height))
                combined.paste(frame, (0, 0))
                combined.paste(panel, (width, 0))
                frame.close()
                panel.close()
                frame = combined
            if writer:
                writer.send(np.asarray(frame))
            images.append(frame)
            if k in (0, len(times)//2, len(times)-1):
                frame.save(output.with_name(output.stem+f'_frame_{k:03d}.png'))
            if k == len(times)//2:
                frame.save(output.with_name(output.stem+'_preview.png'))
            if k % 40 == 0:
                print(f'Ocean render {k+1}/{len(times)}', flush=True)
        if writer:
            writer.close()
            writer = None
        if sidebar and (sidebar.source_hashes != actual_hashes or sidebar.times != times.tolist()):
            raise ValueError('Main ocean view and top view are out of synchronization')
        samples = Image.new('RGB', (output_width, height*3))
        for row, k in enumerate((0, len(images)//2, len(images)-1)):
            samples.paste(images[k], (0, row*height))
        quantization_palette = samples.quantize(colors=256, dither=Image.Dither.NONE)
        quantized = []
        for frame in images:
            converted = frame.quantize(palette=quantization_palette, dither=Image.Dither.NONE)
            rendered_hashes.append(digest(converted.convert('RGB').tobytes()))
            quantized.append(converted)
        quantized[0].save(gif_partial, save_all=True, append_images=quantized[1:], format='GIF',
                          duration=duration, loop=0, disposal=2, optimize=False)
        with Image.open(gif_partial) as decoded:
            if decoded.n_frames != len(times):
                raise ValueError('GIF frame count changed')
            for k, frame in enumerate(ImageSequence.Iterator(decoded)):
                if frame.info['duration'] != duration or frame.size != (output_width, height) or digest(frame.convert('RGB').tobytes()) != rendered_hashes[k]:
                    raise ValueError('GIF readback differs from the rendered images')
        mp4_check = None
        if mp4:
            import imageio_ffmpeg
            reader = imageio_ffmpeg.read_frames(str(movie_partial), pix_fmt='rgb24')
            metadata = next(reader)
            count, errors = 0, []
            for k, data in enumerate(reader):
                if k in (0, len(images)//2, len(images)-1):
                    decoded = np.frombuffer(data, dtype='u1').reshape(height, output_width, 3)
                    errors.append(float(np.abs(decoded.astype(float)-np.asarray(images[k])).mean()))
                count += 1
            if count != len(images) or not math.isclose(metadata['fps'], fps) or max(errors) > 6:
                raise ValueError('MP4 frame count, clock or pixel fidelity failed')
            mp4_check = dict(frames=count, fps=metadata['fps'], sampled_mean_absolute_rgb_errors=errors)
            os.replace(movie_partial, movie_path)
        os.replace(gif_partial, output)
        for frame in quantized:
            frame.close()
        samples.close()
        quantization_palette.close()
    finally:
        if writer:
            writer.close()
        for frame in images:
            frame.close()
        if sidebar:
            sidebar.close()
        gif_partial.unlink(missing_ok=True)
        movie_partial.unlink(missing_ok=True)
        for resource in (mesh, index_buffer, buffer, program, framebuffer, depth_buffer, color_buffer):
            resource.release()
        ctx.release()
    result = dict(passed=True, schema='wave_ocean_render_v1', scene=str(scene), scene_sha256=digest(scene.read_bytes()),
        source_provenance=provenance, source_frame_sha256=actual_hashes, frame_times_s=times.tolist(),
        model_time_offset_s=offset, vertical_datum=datum, climate=summary, view=view,
        vertical_exaggeration=vertical_exaggeration, geometric_resolution='native, conservative all-wet triangles',
        geometry_height='(source eta - constant domain mean eta) * labeled display exaggeration',
        normal_method='Area-weighted triangle normals interpolated at fragment shading',
        material='Fresnel sky reflection + GGX sunlight; optional cosmetic micro-normal texture; no foam or extra geometric waves',
        ocean_palette=palette, water_body_color_srgb=water_color, sun_strength=sun_strength,
        sky_horizon_linear=sky_horizon, sky_zenith_linear=sky_zenith,
        cosmetic_material_ripple_strength=material_ripples, material_displaces_geometry=False,
        illumination='Fixed illustrative daylight, not a reconstruction of observed lighting',
        camera={k:np.asarray(v).tolist() for k, v in camera.items()}, gpu=gpu,
        horizontal_render_origin_m=[float(v) for v in horizontal_origin],
        frames=len(times), fps=fps, playback_speed=dt*fps, playback_s=len(times)/fps,
        pixels=[output_width, height], main_view_pixels=[width, height],
        top_view=sidebar.report() if sidebar else dict(enabled=False),
        rendered_triangles=len(triangles), supersampling=2,
        gif=str(output), gif_bytes=output.stat().st_size, gif_sha256=digest(output.read_bytes()),
        decoded_gif_frame_sha256=rendered_hashes, mp4=str(movie_path) if mp4 else None,
        mp4_sha256=digest(movie_path.read_bytes()) if mp4 else None, mp4_readback=mp4_check,
        wall_seconds=time.monotonic()-started, code_sha256=digest(Path(__file__).read_bytes()),
        top_view_code_sha256=digest(Path(__file__).with_name('ocean_topview.py').read_bytes()),
        software_versions={k:version(k) for k in ('numpy', 'moderngl', 'glcontext', 'Pillow')})
    write_json(output.with_suffix('.json'), result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--view', choices=['overview', 'detail'], default='detail')
    p.add_argument('--vertical-exaggeration', type=float, default=1.)
    p.add_argument('--fps', type=float, default=10.)
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--height', type=int, default=640)
    p.add_argument('--title', default='PHASE-RESOLVED OCEAN SURFACE')
    p.add_argument('--water-color', help='Optional #RRGGBB override for water body color')
    p.add_argument('--palette', choices=['blue-green', 'deep-blue'], default='blue-green')
    p.add_argument('--sun-strength', type=float, default=.08)
    p.add_argument('--material-ripples', type=float, default=0.,
        help='Cosmetic optical normal texture only; 0 disables it, 0.015 is a subtle example')
    p.add_argument('--start-frame', type=int, default=0)
    p.add_argument('--frames', type=int)
    p.add_argument('--no-mp4', action='store_true')
    p.add_argument('--no-top-view', action='store_true',
        help='Omit the synchronized contour sidebar and camera footprint box')
    args = vars(p.parse_args())
    args['mp4'] = not args.pop('no_mp4')
    args['top_view'] = not args.pop('no_top_view')
    result = render_scene(**args)
    print(json.dumps({k:result[k] for k in ('passed', 'gif', 'mp4', 'frames', 'wall_seconds', 'gpu')}, indent=2))


if __name__ == '__main__':
    main()
