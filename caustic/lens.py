"""Refractive surface design from an optimal-transport map.

Geometry (all lengths in metres):
* Light travels along +z.  The lens has a flat back face (entrance) and a
  freeform exit surface z = h(x, y) (zero mean).  The wall is the plane z = D.
* Collimated source: rays reach the exit surface parallel to z.
* Point source: an LED at distance ``source_distance`` in front of the back
  face; the incident direction inside the glass is computed with exact Snell
  refraction at the flat back face.

For every exit point x we know (from the OT map) the wall point T(x) that it
must reach.  The required exit direction d is the unit vector from (x, h(x)) to
(T(x), D).  Vector Snell's law n*i - d || N gives the surface normal N, hence the
surface gradient.  The gradient field is integrated by least squares (DCT
Poisson solve, Neumann BC); h enters d through (D - h), so this is iterated.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import fft

from .ot import Grid, solve_ot


@dataclass
class LensSpec:
    lens_size: float = 0.05        # longer side of the lens aperture [m]
    target_size: float | None = None  # longer side of the wall image [m]; default = lens_size
    n: float = 1.49                # refractive index (PMMA at ~589 nm)
    throw: float = 1.0             # distance exit surface -> wall, D [m]
    min_thickness: float = 0.003   # thinnest point of the block [m]
    source: str = "collimated"     # "collimated" or "point"
    source_distance: float = 0.3   # LED -> back face distance for source="point" [m]
    resolution: int = 256          # solver grid cells along the longer side
    floor: float = 0.05            # added to the target as a fraction of its mean
    ot_iters: int = 300
    ot_tol: float = 2e-3
    height_iters: int = 4
    source_iters: int = 3          # outer passes that update the point-source field
    offset_x: float = 0.0          # lens centre relative to the wall-image centre [m]
    offset_y: float = 0.0          # (for side-by-side lenses that share one wall image)

    def to_dict(self):
        return asdict(self)


@dataclass
class LensDesign:
    spec: LensSpec
    grid: Grid
    xs: np.ndarray            # physical cell-centre x coordinates of the lens [m]
    ys: np.ndarray
    height: np.ndarray        # exit surface h(x, y) [m], zero mean
    target: np.ndarray        # design irradiance on the wall (normalised, mean 1)
    source_density: np.ndarray  # irradiance on the exit plane (normalised, mean 1)
    Tx: np.ndarray            # wall coordinates aimed at [m]
    Ty: np.ndarray
    ot_history: np.ndarray
    back_face_z: float        # z of the flat back face [m]
    info: dict = field(default_factory=dict)

    @property
    def extent(self):
        hx = self.xs[1] - self.xs[0]
        return (self.xs[0] - hx / 2, self.xs[-1] + hx / 2, self.ys[0] - hx / 2, self.ys[-1] + hx / 2)


# ----------------------------------------------------------------------------
def integrate_gradient(p: np.ndarray, q: np.ndarray, dx: float) -> np.ndarray:
    """Least-squares surface from slopes p = dh/dx, q = dh/dy (cell centred).

    Minimises sum (D_x h - p_face)^2 + (D_y h - q_face)^2, whose normal
    equations are a Neumann Poisson problem diagonalised by the DCT-II.
    Returns h with zero mean.
    """
    ny, nx = p.shape
    pf = 0.5 * (p[:, 1:] + p[:, :-1])   # slopes on vertical faces
    qf = 0.5 * (q[1:, :] + q[:-1, :])
    rhs = np.zeros_like(p)
    rhs[:, :-1] -= pf / dx
    rhs[:, 1:] += pf / dx
    rhs[:-1, :] -= qf / dx
    rhs[1:, :] += qf / dx
    lx = (2 - 2 * np.cos(np.pi * np.arange(nx) / nx)) / dx**2
    ly = (2 - 2 * np.cos(np.pi * np.arange(ny) / ny)) / dx**2
    lam = ly[:, None] + lx[None, :]
    rh = fft.dctn(rhs, type=2, norm="ortho")
    with np.errstate(divide="ignore", invalid="ignore"):
        hh = rh / lam
    hh[0, 0] = 0.0
    return fft.idctn(hh, type=2, norm="ortho")


def refract(i: np.ndarray, N: np.ndarray, eta: float):
    """Vector Snell refraction.

    i : (..., 3) unit incident directions; N : (..., 3) unit normals pointing to
    the side the ray goes to (N.i > 0); eta = n_in / n_out.
    Returns (t, ok) with t the unit refracted direction and ok False for TIR.
    """
    c1 = np.sum(N * i, axis=-1)
    k = 1.0 - eta**2 * (1.0 - c1**2)
    ok = k >= 0
    c2 = np.sqrt(np.clip(k, 0, None))
    t = eta * i - (eta * c1 - c2)[..., None] * N
    return t, ok


def point_source_field(X, Y, L_s: float, n: float, t_glass: float):
    """Incident direction in the glass and relative irradiance at the exit plane
    for a Lambertian point LED on axis, L_s in front of a flat back face, with
    t_glass of glass between back face and exit reference plane.

    Uses the radial symmetry of the problem: a ray hitting the back face at
    radius r_b reaches the exit plane at r_x = r_b + t_glass * tan(theta_g).
    Fresnel losses are ignored.
    """
    rx_max = float(np.sqrt(X**2 + Y**2).max()) * 1.05 + 1e-9
    rb = np.linspace(0.0, rx_max, 4001)
    ta = np.arctan(rb / L_s)
    tg = np.arcsin(np.sin(ta) / n)
    rx = rb + t_glass * np.tan(tg)
    Eb = np.cos(ta) ** 4  # Lambertian emitter onto a plane: I0 cos^4 / L^2
    # irradiance at the exit plane: energy in annulus conserved
    drb = np.gradient(rb)
    drx = np.gradient(rx)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ex = Eb * np.where(rx > 0, (rb / np.maximum(rx, 1e-30)) * drb / drx, (1 / (1 + t_glass / (n * L_s))) ** 2)
    Ex[0] = Ex[1]
    R = np.sqrt(X**2 + Y**2)
    th_g = np.interp(R, rx, tg)
    E = np.interp(R, rx, Ex)
    phi = np.arctan2(Y, X)
    s = np.sin(th_g)
    i = np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(th_g)], axis=-1)
    return i, E


def point_source_field_exact(X, Y, H, z_back, L_s: float, n: float, dx: float):
    """Like point_source_field, but with the real glass path to the exit point.

    For each exit point (X, Y, H) find the back-face radius r_b of the ray that
    reaches it (radial fixed point), then the incident direction in the glass and
    the irradiance on the exit surface (projected on the xy plane) from the
    Jacobian of the back-face -> exit-point map.  Lambertian LED, no Fresnel.
    """
    t = H - z_back  # glass path length along z
    R = np.sqrt(X**2 + Y**2)
    rb = R.copy()
    for _ in range(50):
        ta = np.arctan(rb / L_s)
        tg = np.arcsin(np.sin(ta) / n)
        rb_new = R - t * np.tan(tg)
        if np.abs(rb_new - rb).max() < 1e-12:
            rb = rb_new
            break
        rb = rb_new
    ta = np.arctan(rb / L_s)
    tg = np.arcsin(np.sin(ta) / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(R > 0, rb / np.maximum(R, 1e-30), 1.0)
    BX, BY = X * scale, Y * scale
    bxy, bxx = np.gradient(BX, dx)
    byy, byx = np.gradient(BY, dx)
    jac = np.abs(bxx * byy - bxy * byx)
    E = np.cos(ta) ** 4 * jac
    phi = np.arctan2(Y, X)
    s = np.sin(tg)
    i = np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(tg)], axis=-1)
    return i, E


# ----------------------------------------------------------------------------
def design_lens(target: np.ndarray, spec: LensSpec | None = None, verbose: bool = True) -> LensDesign:
    """Design a caustic lens whose wall irradiance approximates ``target``.

    ``target`` is a 2-D array of linear irradiance (any scale) already
    resampled to the solver grid (ny, nx) with square pixels.
    """
    spec = spec or LensSpec()
    ny, nx = target.shape
    grid = Grid(ny, nx)  # unit longer side
    L = spec.lens_size
    W = spec.target_size or L
    dx = L * grid.h

    # physical coordinates, centred on the optical axis
    cx, cy = 0.5 * nx * grid.h, 0.5 * ny * grid.h
    ox, oy = spec.offset_x, spec.offset_y
    xs = (grid.x - cx) * L + ox
    ys = (grid.y - cy) * L + oy
    X, Y = np.meshgrid(xs, ys)

    # target with floor (keeps the map continuous where the image is black)
    t = np.clip(np.asarray(target, float), 0, None)
    t = t / t.mean()
    nu = t + spec.floor
    nu = nu / nu.mean()

    # source irradiance on the exit plane
    if spec.source == "collimated":
        mu = np.ones_like(nu)
        inc = np.zeros(X.shape + (3,)); inc[..., 2] = 1.0
        passes = 1
    elif spec.source == "point":
        inc, mu = point_source_field(X - ox, Y - oy, spec.source_distance, spec.n, spec.min_thickness + 0.5e-3)
        passes = max(1, spec.source_iters)
    else:
        raise ValueError("source must be 'collimated' or 'point'")

    if verbose:
        print(f"[design] grid {ny}x{nx}, lens {L*1e3:.1f} mm, image {W*1e3:.1f} mm, "
              f"D = {spec.throw:.3f} m, n = {spec.n}, source = {spec.source}")
    h = np.zeros_like(X)
    for ps in range(passes):
        mu = mu / mu.mean()
        ot = solve_ot(mu, nu, grid, iters=spec.ot_iters, tol=spec.ot_tol, verbose=verbose)
        Tx = (ot["Tx"] - cx) * W
        Ty = (ot["Ty"] - cy) * W
        for k in range(spec.height_iters):
            d = np.stack([Tx - X, Ty - Y, spec.throw - h], axis=-1)
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
            N = spec.n * inc - d
            p = -N[..., 0] / N[..., 2]
            q = -N[..., 1] / N[..., 2]
            h_new = integrate_gradient(p, q, dx)
            change = np.abs(h_new - h).max()
            h = h_new
            if verbose:
                print(f"[design] pass {ps} height iteration {k}: max change {change*1e6:.2f} um")
        if spec.source == "point" and ps < passes - 1:
            inc, mu = point_source_field_exact(X - ox, Y - oy, h, h.min() - spec.min_thickness,
                                               spec.source_distance, spec.n, dx)
    # how far the integrated surface is from the requested slopes (curl part)
    gy, gx = np.gradient(h, dx)
    slope_resid = np.sqrt(((gx - p) ** 2 + (gy - q) ** 2)[2:-2, 2:-2].mean())
    back_z = h.min() - spec.min_thickness
    info = dict(
        relief_pv_mm=float((h.max() - h.min()) * 1e3),
        max_slope_rad=float(np.sqrt(gx**2 + gy**2).max()),
        rms_slope_rad=float(np.sqrt((gx**2 + gy**2).mean())),
        max_thickness_mm=float((h.max() - back_z) * 1e3),
        min_thickness_mm=float(spec.min_thickness * 1e3),
        slope_residual_rms_rad=float(slope_resid),
        ot_iterations=int(len(ot["history"])),
        ot_misplaced_mass=float(ot["history"][-1]),
        ot_supersample=list(ot["supersample"]),
        pixel_mm=float(dx * 1e3),
    )
    info["max_slope_deg"] = float(np.degrees(np.arctan(info["max_slope_rad"])))
    return LensDesign(spec=spec, grid=grid, xs=xs, ys=ys, height=h, target=nu,
                      source_density=mu, Tx=Tx, Ty=Ty, ot_history=ot["history"],
                      back_face_z=back_z, info=info)
