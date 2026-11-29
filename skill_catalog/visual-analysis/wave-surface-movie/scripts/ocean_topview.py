"""Synchronized native-grid elevation contours and perspective-camera locator."""
from __future__ import annotations

import numpy as np
from PIL import Image

from wave_surface_movie import clock_label, digest


def visible_footprint(matrix, width, height):
    """Intersect the unobscured main-view rectangle with render z=0 (mean water)."""
    matrix = np.asarray(matrix, float)
    factor = width/960
    top = 1-2*int(100*factor)/height
    bottom = 1-2*(height-int(73*factor))/height
    corners = []
    for u, v in [(-1, bottom), (1, bottom), (1, top), (-1, top)]:
        coefficients = np.stack((matrix[0, :2]-u*matrix[3, :2],
                                 matrix[1, :2]-v*matrix[3, :2]))
        rhs = np.array([u*matrix[3, 3]-matrix[0, 3], v*matrix[3, 3]-matrix[1, 3]])
        point = np.linalg.solve(coefficients, rhs)
        if not np.isfinite(point).all() or (matrix @ np.r_[point, 0., 1.])[3] <= 0:
            raise ValueError('Camera footprint does not intersect the mean-water plane in front of the camera')
        corners.append(point)
    return np.array(corners)


class TopView:
    """Fixed geographic axes, masks and color limits; update from the main frame's eta."""

    def __init__(self, *, x, y, wet, mean, clip, camera, main_width, height, width):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import BoundaryNorm
        from matplotlib.figure import Figure
        from matplotlib.patches import Polygon
        from matplotlib import colormaps

        self.width, self.height = width, height
        self.wet = wet.copy()
        self.mean = np.asarray(mean, float)
        if self.mean.shape != wet.shape or not np.isfinite(self.mean[wet]).all():
            raise ValueError('Top view requires finite full-window mean elevation at analysis-water nodes')
        self.reference_origin = [float(x[0]), float(y[0])]
        origin = np.array([.5*(x[0]+x[-1]), .5*(y[0]+y[-1])])
        self.footprint = visible_footprint(camera['matrix'], main_width, height)+origin
        self.x, self.y = (x-x[0])/1000, (y-y[0])/1000
        anomaly = np.asarray(clip[:, wet], float)-self.mean[wet]
        self.limit = max(.01, float(np.quantile(np.abs(anomaly), .99)))
        self.levels = np.linspace(-self.limit, self.limit, 21)
        self.cell_wet = wet[:-1, :-1] & wet[:-1, 1:] & wet[1:, :-1] & wet[1:, 1:]
        # Both the color cells and contour lines omit cells touching any excluded node.
        self.source_hashes, self.anomaly_hashes, self.times = [], [], []
        self.figure = Figure(figsize=(width/100, height/100), dpi=100, facecolor='#f4f7f8')
        self.canvas = FigureCanvasAgg(self.figure)
        scale = min(width/400, height/640)
        self.figure.text(.09, .957, 'TOP VIEW  /  FULL NEST', fontsize=12*scale,
                         weight='bold', color='#183a48', va='top')
        self.stamp = self.figure.text(.09, .905, '', fontsize=10*scale, color='#345563')
        self.figure.text(.09, .866, 'Surface departure from local time mean',
                         fontsize=9*scale, color='#345563')
        self.ax = self.figure.add_axes([.17, .29, .76, .53])
        self.ax.set_facecolor('#d9dee0')
        norm = BoundaryNorm(self.levels, 256, clip=True)
        cmap = colormaps['RdBu_r']
        self.colors = self.ax.pcolormesh(self.x, self.y,
            np.ma.masked_where(~self.cell_wet, np.zeros(self.cell_wet.shape)),
            shading='flat', cmap=cmap, norm=norm, rasterized=True)
        self.ax.add_patch(Polygon((self.footprint-np.asarray(self.reference_origin))/1000,
            facecolor='none', edgecolor='#162c37', linewidth=3, zorder=4))
        self.ax.add_patch(Polygon((self.footprint-np.asarray(self.reference_origin))/1000,
            facecolor='none', edgecolor='#ffc43d', linewidth=1.7, zorder=5))
        self.ax.set(xlim=(self.x[0], self.x[-1]), ylim=(self.y[0], self.y[-1]),
                    aspect='equal', xlabel='Grid X (km)', ylabel='Grid Y (km)')
        self.ax.tick_params(labelsize=8*scale)
        self.ax.xaxis.label.set_size(9*scale)
        self.ax.yaxis.label.set_size(9*scale)
        self.ax.xaxis.label.set_color('#345563')
        self.ax.yaxis.label.set_color('#345563')
        bar = self.figure.colorbar(self.colors, cax=self.figure.add_axes([.18, .166, .73, .021]),
            orientation='horizontal', extend='both', ticks=[-self.limit, 0, self.limit])
        bar.set_ticklabels([f'{-self.limit:.2f}', '0', f'{self.limit:.2f}'])
        bar.ax.tick_params(labelsize=8*scale)
        bar.set_label('Elevation anomaly (m) · fixed scale', fontsize=9*scale, color='#345563')
        self.figure.text(.09, .083, 'Gold box: main camera view at mean water', fontsize=8.5*scale, color='#345563')
        self.figure.text(.09, .050, 'Gray: excluded land / sponge / dry cells', fontsize=8.5*scale, color='#345563')
        self.figure.text(.09, .017, 'Same model frame in both panels', fontsize=8.5*scale, color='#345563')
        self.lines = None

    def render(self, eta, elapsed):
        if eta.shape != self.wet.shape or not np.isfinite(eta[self.wet]).all():
            raise ValueError('Unavailable or mismatched elevation in top view')
        anomaly = np.asarray(eta, float)-self.mean
        cells = .25*(anomaly[:-1, :-1]+anomaly[:-1, 1:]+anomaly[1:, :-1]+anomaly[1:, 1:])
        self.colors.set_array(np.ma.masked_where(~self.cell_wet, cells))
        if self.lines is not None:
            self.lines.remove()
        self.lines = self.ax.contour(self.x, self.y, np.ma.masked_where(~self.wet, anomaly),
            levels=self.levels[2:-2:4], colors='#173c50', linewidths=.25, alpha=.35, corner_mask=False)
        self.stamp.set_text(f'Recorded {clock_label(elapsed)}')
        self.canvas.draw()
        self.source_hashes.append(digest(np.ascontiguousarray(eta[self.wet]).tobytes()))
        self.anomaly_hashes.append(digest(np.ascontiguousarray(anomaly[self.wet]).tobytes()))
        self.times.append(float(elapsed))
        return Image.fromarray(np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy())

    def report(self):
        return dict(enabled=True, pixels=[self.width, self.height],
            quantity='eta minus full-statistics-window local temporal mean, metres',
            color_limits_m=[-self.limit, self.limit], color_levels_m=self.levels.tolist(),
            color_map='RdBu_r', color_limit_method='99th percentile absolute anomaly over clip; fixed for all frames',
            geometry='Native rectilinear cells; average four corners for color; no cell touching dry nodes',
            contour_method='Native nodal anomalies with corner_mask=False',
            grid_origin_m=self.reference_origin, footprint_projected_m=self.footprint.tolist(),
            footprint_reference='Visible main viewport excluding text bands, intersected with mean-water plane; approximate moving-surface footprint',
            frame_times_s=self.times, source_frame_sha256=self.source_hashes,
            anomaly_frame_sha256=self.anomaly_hashes)

    def close(self):
        self.figure.clear()
