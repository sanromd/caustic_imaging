"""Physics and numerics checks.  Run: python -m pytest -q tests"""
import numpy as np

from caustic import LensSpec, design_lens, trace_lens, irradiance
from caustic.lens import refract, integrate_gradient
from caustic.ot import Grid, legendre_2d, _legendre_1d
import caustic.ot as ot
from caustic.trace import wall_extent


def test_snell_matches_scalar_law():
    n = 1.49
    for th in np.radians([0, 5, 20, 40]):
        N = np.array([0.0, 0.0, 1.0])
        i = np.array([np.sin(th), 0.0, np.cos(th)])
        t, ok = refract(i, N, n)
        assert ok
        assert np.isclose(n * np.sin(th), t[0], atol=1e-12)  # n1 sin1 = n2 sin2, n2 = 1
        assert np.isclose(np.linalg.norm(t), 1.0)
    # total internal reflection beyond the critical angle
    th = np.arcsin(1 / n) + 0.01
    _, ok = refract(np.array([np.sin(th), 0, np.cos(th)]), np.array([0, 0, 1.0]), n)
    assert not ok


def test_integrate_gradient_recovers_surface():
    ny, nx, dx = 48, 64, 1e-3
    y, x = np.mgrid[0:ny, 0:nx] * dx
    h = 1e-3 * np.sin(x / 0.02) * np.cos(y / 0.015) + 0.5 * (x**2 - y**2)
    gy, gx = np.gradient(h, dx)
    hr = integrate_gradient(gx, gy, dx)
    err = (hr - hr.mean()) - (h - h.mean())
    assert np.abs(err).max() < 2e-3 * np.ptp(h)


def test_legendre_numba_matches_brute_force():
    g = Grid(40, 56)
    F = np.random.default_rng(0).random((40, 56)) + 3 * g.X**2
    a = legendre_2d(F, g)
    have = ot.HAVE_NUMBA
    ot.HAVE_NUMBA = False
    try:
        b = legendre_2d(F, g)
    finally:
        ot.HAVE_NUMBA = have
    assert np.allclose(a, b)


def test_uniform_target_gives_flat_lens():
    spec = LensSpec(resolution=64)
    des = design_lens(np.ones((64, 64)), spec, verbose=False)
    assert des.info["relief_pv_mm"] < 1e-3  # < 1 um


def test_magnified_uniform_target_is_paraxial_paraboloid():
    """T(x) = M x needs h = (M - 1) r^2 / (2 D (n - 1)) in the paraxial limit."""
    M, D, n, L = 2.0, 1.0, 1.49, 0.05
    spec = LensSpec(resolution=64, lens_size=L, target_size=M * L, throw=D, n=n)
    des = design_lens(np.ones((64, 64)), spec, verbose=False)
    X, Y = np.meshgrid(des.xs, des.ys)
    A = np.stack([(X**2 + Y**2).ravel(), np.ones(X.size)], 1)
    a = np.linalg.lstsq(A, des.height.ravel(), rcond=None)[0][0]
    a_par = (M - 1) / (2 * D * (n - 1))
    assert abs(a / a_par - 1) < 0.02
    # the trace must spread the light uniformly over the 2x larger square
    tr = trace_lens(des, rays_per_cell=4)
    E, frac = irradiance(tr, D, (32, 32), wall_extent(des))
    assert frac > 0.99
    assert E[2:-2, 2:-2].std() / E[2:-2, 2:-2].mean() < 0.05


def test_energy_conservation_collimated():
    from caustic.targets import builtin_target
    spec = LensSpec(resolution=64)
    des = design_lens(builtin_target("chart", 64), spec, verbose=False)
    tr = trace_lens(des, rays_per_cell=3)
    E, frac = irradiance(tr, spec.throw, des.height.shape, wall_extent(des))
    assert tr["budget"]["lost_tir"] == 0 and tr["budget"]["lost_sidewall"] == 0
    assert frac > 0.98
    assert np.isclose(E.sum() / E.size, frac)
