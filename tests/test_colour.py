"""Colour-mode checks.  Run: python -m pytest -q tests"""
import numpy as np

from caustic import LensSpec, design_lens, trace_lens, irradiance
from caustic.colour import (LAM, cmf, cauchy_index, image_to_led_power, led_power_to_xyz, M_SRGB,
                            DEFAULT_LEDS)
from caustic.trace import wall_extent


def test_cmf_equal_energy_white():
    w = np.trapezoid(cmf(LAM), LAM, axis=0)
    xy = w[:2] / w.sum()
    assert np.allclose(xy, 1 / 3, atol=0.005)


def test_cauchy_matches_nd_and_abbe():
    n_d, V = 1.49, 57.4
    nF, nd, nC = cauchy_index([486.1, 587.6, 656.3], n_d, V)
    assert np.isclose(nd, n_d)
    assert np.isclose((nd - 1) / (nF - nC), V)


def test_led_power_reproduces_in_gamut_colours():
    rgb = np.random.default_rng(1).random((20, 20, 3))
    P, info = image_to_led_power(rgb, DEFAULT_LEDS)
    assert info["out_of_gamut_fraction"] == 0.0  # sRGB lies inside this LED triangle
    assert np.allclose(led_power_to_xyz(P, DEFAULT_LEDS), rgb @ M_SRGB.T, atol=1e-10)


def test_off_axis_lens_is_exact_prism_and_lands_on_axis():
    ox, D, n = 0.055, 1.0, 1.49
    spec = LensSpec(resolution=48, offset_x=ox, throw=D, n=n)
    des = design_lens(np.ones((48, 48)), spec, verbose=False)
    gy, gx = np.gradient(des.height, des.xs[1] - des.xs[0])
    d = np.array([-ox, 0.0, D]); d /= np.linalg.norm(d)
    expected = d[0] / (n - d[2])  # exact Snell for the central ray
    assert abs(gx.mean() / expected - 1) < 0.02
    tr = trace_lens(des, rays_per_cell=3)
    E, frac = irradiance(tr, D, (24, 24), wall_extent(des))
    assert frac > 0.99
    assert E[2:-2, 2:-2].std() / E[2:-2, 2:-2].mean() < 0.05
