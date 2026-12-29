"""Independent forward ray trace of a lens design (exact vector Snell refraction).

The trace does not use the OT map.  It only uses the height map, interpolated
with a bicubic spline, its analytic derivatives for the normals, and the
source geometry.  The wall irradiance is a weighted 2-D histogram of the ray
hits, so it checks the whole chain (OT map, Snell inversion, slope
integration).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .lens import LensDesign, refract


class Surface:
    def __init__(self, design: LensDesign):
        x0, x1, y0, y1 = design.extent
        self.spl = RectBivariateSpline(design.ys, design.xs, design.height, kx=3, ky=3, s=0,
                                       bbox=[y0, y1, x0, x1])
        self.extent = (x0, x1, y0, y1)

    def h(self, x, y):
        return self.spl.ev(y, x)

    def normal(self, x, y):
        hx = self.spl.ev(y, x, dx=0, dy=1)
        hy = self.spl.ev(y, x, dx=1, dy=0)
        N = np.stack([-hx, -hy, np.ones_like(hx)], axis=-1)
        return N / np.linalg.norm(N, axis=-1, keepdims=True)


def _jittered_points(extent, nx, ny, s, rng):
    x0, x1, y0, y1 = extent
    gx = (np.arange(nx * s) + rng.random(nx * s * ny * s).reshape(ny * s, nx * s)) / (nx * s)
    gy = (np.arange(ny * s)[:, None] + rng.random((ny * s, nx * s))) / (ny * s)
    return x0 + (x1 - x0) * gx.ravel(), y0 + (y1 - y0) * gy.ravel()


def trace_lens(design: LensDesign, n: float | None = None, rays_per_cell: int = 4,
               source: str | None = None, source_distance: float | None = None,
               source_diameter: float = 0.0, angular_diameter: float = 0.0,
               beam_tilt=(0.0, 0.0), source_shift=(0.0, 0.0),
               seed: int = 0, chunk: int = 1_000_000):
    """Trace rays through the lens.

    Parameters
    ----------
    n : refractive index used in the trace (default: design index); use it for
        dispersion checks.
    rays_per_cell : s, so s*s jittered rays per design cell.
    source : "collimated" or "point" (default: as designed).
    source_diameter : LED diameter [m] for the point source (uniform disk,
        Lambertian).  0 gives a point source.
    angular_diameter : full angular diameter [rad] of a distant extended source
        (collimated case, e.g. the Sun, 9.3e-3 rad).  0 gives a perfectly
        collimated beam.
    beam_tilt : (tx, ty) [rad] tilt of the collimated beam (alignment error).
    source_shift : (dx, dy) [m] lateral shift of the point LED from the lens
        axis (alignment error).  The LED sits on the axis of its own lens,
        which is at (spec.offset_x, spec.offset_y).

    Returns dict with exit points P (N,3), directions d (N,3), weights w (N,),
    launch index idx (N,) of each surviving ray, and the power budget.
    """
    spec = design.spec
    n = spec.n if n is None else n
    source = source or spec.source
    L_s = spec.source_distance if source_distance is None else source_distance
    rng = np.random.default_rng(seed)
    surf = Surface(design)
    ny, nx = design.height.shape
    zb = design.back_face_z
    bx, by = _jittered_points(surf.extent, nx, ny, rays_per_cell, rng)
    Ntot = bx.size

    P_all, d_all, w_all, idx_all = [], [], [], []
    lost_side = lost_tir = 0.0
    w_in_total = 0.0
    for a in range(0, Ntot, chunk):
        x = bx[a:a + chunk]; y = by[a:a + chunk]; m = x.size
        ids = np.arange(a, a + m)
        if source == "collimated":
            if angular_diameter > 0:
                # uniform over a disk of directions (small-angle)
                r = 0.5 * angular_diameter * np.sqrt(rng.random(m))
                th = 2 * np.pi * rng.random(m)
                ia = np.stack([np.tan(r) * np.cos(th), np.tan(r) * np.sin(th), np.ones(m)], -1)
                ia /= np.linalg.norm(ia, axis=-1, keepdims=True)
            else:
                ia = np.zeros((m, 3)); ia[:, 2] = 1.0
            if beam_tilt[0] or beam_tilt[1]:
                ia[:, 0] += np.tan(beam_tilt[0]) * ia[:, 2]
                ia[:, 1] += np.tan(beam_tilt[1]) * ia[:, 2]
                ia /= np.linalg.norm(ia, axis=-1, keepdims=True)
            w = np.ones(m)
        elif source == "point":
            # emitter point on a disk facing +z, at z = zb - L_s
            r = 0.5 * source_diameter * np.sqrt(rng.random(m))
            th = 2 * np.pi * rng.random(m)
            ex = r * np.cos(th) + spec.offset_x + source_shift[0]
            ey = r * np.sin(th) + spec.offset_y + source_shift[1]
            v = np.stack([x - ex, y - ey, np.full(m, L_s)], -1)
            R = np.linalg.norm(v, axis=-1)
            ia = v / R[:, None]
            # Lambertian emitter, irradiance on the back face per unit area
            w = ia[:, 2] * ia[:, 2] / R**2
            w = w / (1.0 / L_s**2)
        else:
            raise ValueError(source)
        w_in_total += w.sum()
        # refraction at the flat back face (air -> glass)
        Nb = np.zeros((m, 3)); Nb[:, 2] = 1.0
        ig, _ = refract(ia, Nb, 1.0 / n)
        # intersect with the exit surface z = h(x, y): fixed-point iteration
        xe, ye = x.copy(), y.copy()
        for _ in range(8):
            ze = surf.h(xe, ye)
            tpar = (ze - zb) / ig[:, 2]
            xe = x + tpar * ig[:, 0]
            ye = y + tpar * ig[:, 1]
        x0, x1, y0, y1 = surf.extent
        inside = (xe >= x0) & (xe <= x1) & (ye >= y0) & (ye <= y1)
        lost_side += w[~inside].sum()
        xe, ye, ig, w, ids = xe[inside], ye[inside], ig[inside], w[inside], ids[inside]
        ze = surf.h(xe, ye)
        N = surf.normal(xe, ye)
        d, ok = refract(ig, N, n)
        lost_tir += w[~ok].sum()
        P_all.append(np.stack([xe[ok], ye[ok], ze[ok]], -1))
        d_all.append(d[ok]); w_all.append(w[ok]); idx_all.append(ids[ok])
    P = np.concatenate(P_all); d = np.concatenate(d_all); w = np.concatenate(w_all)
    idx = np.concatenate(idx_all)
    budget = dict(rays=int(Ntot), lost_sidewall=float(lost_side / w_in_total),
                  lost_tir=float(lost_tir / w_in_total))
    return dict(P=P, d=d, w=w, idx=idx, budget=budget, w_in_total=w_in_total)


def land(tr, D):
    """Wall hit points for a wall at z = D."""
    P, d = tr["P"], tr["d"]
    t = (D - P[:, 2]) / d[:, 2]
    return P[:, 0] + t * d[:, 0], P[:, 1] + t * d[:, 1]


def irradiance(tr, D, shape, extent):
    """Bilinear-deposit histogram of wall hits on a grid.

    Returns (E, frac_in): irradiance normalised to mean 1 over the grid if all
    power arrived, and the fraction of launched power landing on the grid.
    """
    ny, nx = shape
    x0, x1, y0, y1 = extent
    X, Y = land(tr, D)
    u = (X - x0) / (x1 - x0) * nx - 0.5
    v = (Y - y0) / (y1 - y0) * ny - 0.5
    w = tr["w"]
    ok = (u > -0.5) & (u < nx - 0.5) & (v > -0.5) & (v < ny - 0.5)
    frac_in = w[ok].sum() / tr["w_in_total"]
    u = np.clip(u[ok], 0, nx - 1); v = np.clip(v[ok], 0, ny - 1); w = w[ok]
    i0 = np.minimum(np.floor(u).astype(int), nx - 2); j0 = np.minimum(np.floor(v).astype(int), ny - 2)
    fu = u - i0; fv = v - j0
    E = np.zeros(ny * nx)
    for dj, wj in ((0, 1 - fv), (1, fv)):
        for di, wi in ((0, 1 - fu), (1, fu)):
            E += np.bincount((j0 + dj) * nx + i0 + di, weights=w * wi * wj, minlength=nx * ny)
    E = E.reshape(ny, nx)
    E = E / (tr["w_in_total"] / (nx * ny))
    return E, float(frac_in)


def wall_extent(design: LensDesign):
    """Extent of the target image on the wall [m]."""
    spec = design.spec
    W = spec.target_size or spec.lens_size
    ny, nx = design.height.shape
    sx = W * nx / max(nx, ny); sy = W * ny / max(nx, ny)
    return (-sx / 2, sx / 2, -sy / 2, sy / 2)
