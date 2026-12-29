"""Colour projection with three caustic lenses, one per LED colour.

A clear lens only redistributes the light it receives, so one lens under white
light gives a luminance image.  Here a colour image is split into three power
maps, one for each of a red, green, and blue LED.  Each LED lights its own lens,
the three lenses sit side by side, and each lens carries a prism term so that
the three images land on the same area of the wall.  The wall colour is the
additive sum of the three LED spectra weighted by the traced irradiance.

Colorimetry: CIE 1931 2-degree colour matching functions from the multi-lobe
Gaussian fit of Wyman, Sloan and Shirley (JCGT 2013); sRGB (D65) primaries;
CIEDE2000 colour difference.  LED spectra are Gaussian in wavelength.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from skimage.color import xyz2lab, deltaE_ciede2000
from skimage.registration import phase_cross_correlation

from .lens import LensSpec, design_lens
from .trace import trace_lens, irradiance, wall_extent, land
from .metrics import compare

LAM = np.arange(360.0, 831.0, 1.0)  # nm

# linear sRGB (D65) -> XYZ
M_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])


def _g(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def cmf(lam):
    """CIE 1931 2-degree x, y, z colour matching functions (Wyman et al. 2013 fit)."""
    x = 1.056 * _g(lam, 599.8, 37.9, 31.0) + 0.362 * _g(lam, 442.0, 16.0, 26.7) - 0.065 * _g(lam, 501.1, 20.4, 26.2)
    y = 0.821 * _g(lam, 568.8, 46.9, 40.5) + 0.286 * _g(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _g(lam, 437.0, 11.8, 36.0) + 0.681 * _g(lam, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], -1)


@dataclass
class LED:
    name: str
    peak_nm: float
    fwhm_nm: float

    def spectrum(self, lam=LAM):
        s = self.fwhm_nm / (2 * np.sqrt(2 * np.log(2)))
        S = np.exp(-0.5 * ((lam - self.peak_nm) / s) ** 2)
        return S / np.trapezoid(S, lam)  # unit radiant power

    def xyz(self):
        """Tristimulus values per unit radiant power (relative units)."""
        return np.trapezoid(self.spectrum()[:, None] * cmf(LAM), LAM, axis=0)


# typical RGB LED peaks and widths (recalled, medium confidence)
DEFAULT_LEDS = (LED("red", 625.0, 20.0), LED("green", 525.0, 35.0), LED("blue", 460.0, 25.0))


def cauchy_index(lam_nm, n_d=1.49, abbe=57.4):
    """n(lambda) = A + B / lambda^2 through n_d (587.6 nm) with the given Abbe number."""
    lF, ld, lC = 486.1e-3, 587.6e-3, 656.3e-3  # um
    B = ((n_d - 1) / abbe) / (1 / lF**2 - 1 / lC**2)
    A = n_d - B / ld**2
    return A + B / (np.asarray(lam_nm) * 1e-3) ** 2


def led_matrix(leds):
    """3x3 matrix, columns = XYZ per unit radiant power of each LED."""
    return np.stack([l.xyz() for l in leds], 1)


def image_to_led_power(rgb_linear, leds):
    """Per-pixel LED radiant powers that reproduce the image colours.

    Solves XYZ_image = M_led p for each pixel and clips negative powers (colours
    outside the LED gamut).  Returns (P (ny, nx, 3), info).
    """
    XYZ = rgb_linear @ M_SRGB.T
    M = led_matrix(leds)
    P = XYZ @ np.linalg.inv(M).T
    neg = P < 0
    info = dict(out_of_gamut_fraction=float(neg.any(-1).mean()),
                clipped_power_fraction=float(-P[neg].sum() / np.abs(P).sum()))
    P = np.clip(P, 0, None)
    return P, info


def led_power_to_xyz(P, leds):
    return P @ led_matrix(leds).T


def xyz_to_srgb_display(XYZ, scale):
    """XYZ -> gamma-encoded sRGB in 0..1 for display, after multiplying by scale."""
    rgb = (XYZ * scale) @ np.linalg.inv(M_SRGB).T
    c = np.clip(rgb, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def delta_e(XYZ_a, XYZ_b, scale):
    """CIEDE2000 between two XYZ images after the same exposure scale (white Y = 1)."""
    la = xyz2lab(np.clip(XYZ_a * scale, 0, None), illuminant="D65")
    lb = xyz2lab(np.clip(XYZ_b * scale, 0, None), illuminant="D65")
    return deltaE_ciede2000(la, lb)


# ----------------------------------------------------------------------------
def design_colour(rgb_linear, spec: LensSpec, leds=DEFAULT_LEDS, abbe=57.4, pitch=None, verbose=True):
    """Design three lenses (R, G, B LEDs) side by side along x.

    Each lens is designed at its LED's peak wavelength with n from a Cauchy fit
    to (spec.n at 587.6 nm, abbe).  Returns dict with designs, LED power maps,
    channel targets (with floor), and power shares.
    """
    pitch = pitch if pitch is not None else spec.lens_size + 0.005
    P, ginfo = image_to_led_power(rgb_linear, leds)
    designs, targets = [], []
    for k, led in enumerate(leds):
        nk = float(cauchy_index(led.peak_nm, spec.n, abbe))
        sk = replace(spec, n=nk, offset_x=(k - 1) * pitch, offset_y=0.0)
        if verbose:
            print(f"[colour] {led.name} LED {led.peak_nm:.0f} nm: n = {nk:.4f}, lens centre x = {sk.offset_x*1e3:.0f} mm")
        Pk = P[..., k]
        if Pk.max() <= 0:
            Pk = np.ones_like(Pk) * 1e-6
        d = design_lens(Pk, sk, verbose=False)
        designs.append(d)
        # absolute channel target including the floor that the design used
        targets.append(Pk + spec.floor * Pk.mean())
    T = np.stack(targets, -1)
    share = T.reshape(-1, 3).sum(0)
    return dict(designs=designs, leds=leds, P=P, T=T, power_share=share / share.sum(),
                gamut=ginfo, pitch=pitch, abbe=abbe, n_d=spec.n)


def _spectral_trace(des, led, n_d, abbe, rays_per_cell, shape, ext, D, nsamp=5, seed=0, **kw):
    """Irradiance under the LED's full spectrum: weighted sum of traces at nsamp wavelengths."""
    s = led.fwhm_nm / (2 * np.sqrt(2 * np.log(2)))
    lam = led.peak_nm + s * np.linspace(-2, 2, nsamp)
    w = np.exp(-0.5 * ((lam - led.peak_nm) / s) ** 2); w /= w.sum()
    E = 0.0
    for lk, wk in zip(lam, w):
        tr = trace_lens(des, n=float(cauchy_index(lk, n_d, abbe)), rays_per_cell=rays_per_cell, seed=seed, **kw)
        Ek, _ = irradiance(tr, D, shape, ext)
        E = E + wk * Ek
    return E


def simulate_colour(cd, rays_per_cell=4, tolerance=True, verbose=True):
    """Ray-trace the three lenses, add the LED colours on the wall, and score the result."""
    designs, leds, T = cd["designs"], cd["leds"], cd["T"]
    spec = designs[0].spec
    shape = T.shape[:2]
    ext = wall_extent(designs[0])
    pix = (ext[1] - ext[0]) / shape[1]
    D = spec.throw
    W = np.zeros_like(T)
    out = dict(channels=[], images={})
    for k, (des, led) in enumerate(zip(designs, leds)):
        Ek = _spectral_trace(des, led, cd["n_d"], cd["abbe"], rays_per_cell, shape, ext, D, seed=k)
        W[..., k] = Ek * T[..., k].mean()  # same total power as the target channel
        m = compare(W[..., k], T[..., k])
        shift, _, _ = phase_cross_correlation(T[..., k], W[..., k], upsample_factor=20, normalization=None)
        # dispersion across the LED band: same rays at peak -/+ FWHM/2
        lo, hi = led.peak_nm - led.fwhm_nm / 2, led.peak_nm + led.fwhm_nm / 2
        trl = trace_lens(des, n=float(cauchy_index(lo, cd["n_d"], cd["abbe"])), rays_per_cell=2, seed=7)
        trh = trace_lens(des, n=float(cauchy_index(hi, cd["n_d"], cd["abbe"])), rays_per_cell=2, seed=7)
        _, il, ih = np.intersect1d(trl["idx"], trh["idx"], return_indices=True)
        xl, yl = land(trl, D); xh, yh = land(trh, D)
        sep = np.hypot(xl[il] - xh[ih], yl[il] - yh[ih])
        ch = dict(led=led.name, peak_nm=led.peak_nm, fwhm_nm=led.fwhm_nm, n=des.spec.n,
                  lens_centre_x_mm=des.spec.offset_x * 1e3, power_share=float(cd["power_share"][k]),
                  pearson=m["pearson"], ssim=m["ssim"],
                  registration_mm=float(np.hypot(*shift) * pix * 1e3),
                  band_spread_rms_mm=float(np.sqrt((sep**2).mean()) * 1e3),
                  band_spread_max_mm=float(sep.max() * 1e3),
                  relief_pv_mm=des.info["relief_pv_mm"], max_slope_deg=des.info["max_slope_deg"],
                  max_thickness_mm=des.info["max_thickness_mm"])
        out["channels"].append(ch)
        if verbose:
            print(f"[colour] {led.name}: r = {ch['pearson']:.4f}, SSIM = {ch['ssim']:.3f}, "
                  f"registration {ch['registration_mm']:.3f} mm, band spread rms {ch['band_spread_rms_mm']:.3f} mm")
    XYZ_t = led_power_to_xyz(T, leds)
    XYZ_w = led_power_to_xyz(W, leds)
    scale = 1.0 / np.percentile(XYZ_t[..., 1], 99.5)
    dE = delta_e(XYZ_w, XYZ_t, scale)
    out["images"].update(W=W, XYZ_t=XYZ_t, XYZ_w=XYZ_w, dE=dE, scale=scale)
    lit = XYZ_t[..., 1] * scale > 0.1  # image areas brighter than 10 % of white
    out["colour"] = dict(deltaE2000_mean=float(dE.mean()), deltaE2000_median=float(np.median(dE)),
                         deltaE2000_p95=float(np.percentile(dE, 95)),
                         lit_fraction=float(lit.mean()),
                         deltaE2000_mean_lit=float(dE[lit].mean()) if lit.any() else float("nan"),
                         deltaE2000_median_lit=float(np.median(dE[lit])) if lit.any() else float("nan"),
                         deltaE2000_mean_blur2px=float(delta_e(
                             np.stack([ndimage.gaussian_filter(XYZ_w[..., c], 2) for c in range(3)], -1),
                             np.stack([ndimage.gaussian_filter(XYZ_t[..., c], 2) for c in range(3)], -1),
                             scale).mean()))
    if verbose:
        c = out["colour"]
        print(f"[colour] CIEDE2000 mean {c['deltaE2000_mean']:.2f}, median {c['deltaE2000_median']:.2f}, "
              f"95th pct {c['deltaE2000_p95']:.2f}; lit areas mean {c['deltaE2000_mean_lit']:.2f}, "
              f"median {c['deltaE2000_median_lit']:.2f}; 2 px blur mean {c['deltaE2000_mean_blur2px']:.2f}")
    if tolerance:
        # misalign the green channel: 1 mrad beam tilt (collimated) or 1 mm LED shift (point source)
        des, led = designs[1], leds[1]
        if spec.source == "collimated":
            kw = dict(beam_tilt=(1e-3, 0.0)); label = "green beam tilted 1 mrad"
        else:
            kw = dict(source_shift=(1e-3, 0.0)); label = "green LED shifted 1 mm"
        Eg = _spectral_trace(des, led, cd["n_d"], cd["abbe"], rays_per_cell, shape, ext, D, seed=11, **kw)
        Wm = W.copy(); Wm[..., 1] = Eg * T[..., 1].mean()
        shift, _, _ = phase_cross_correlation(T[..., 1], Wm[..., 1], upsample_factor=20, normalization=None)
        dEm = delta_e(led_power_to_xyz(Wm, leds), XYZ_t, scale)
        out["tolerance"] = dict(case=label, green_shift_mm=float(np.hypot(*shift) * pix * 1e3),
                                deltaE2000_mean=float(dEm.mean()), deltaE2000_p95=float(np.percentile(dEm, 95)))
        out["images"]["XYZ_misaligned"] = led_power_to_xyz(Wm, leds)
        if verbose:
            t = out["tolerance"]
            print(f"[colour] tolerance ({label}): green moves {t['green_shift_mm']:.2f} mm, "
                  f"CIEDE2000 mean {t['deltaE2000_mean']:.2f}")
    return out


def colour_figures(cd, sim, outdir, original_rgb=None, title=""):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    designs, leds = cd["designs"], cd["leds"]
    ext_w = np.array(wall_extent(designs[0])) * 1e3
    sc = sim["images"]["scale"]
    files = []

    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    if original_rgb is not None:
        o = original_rgb / np.percentile(original_rgb @ np.array([0.2126, 0.7152, 0.0722]), 99.5)
        c = np.clip(o, 0, 1)
        ax[0, 0].imshow(np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055), origin="lower", extent=ext_w)
        ax[0, 0].set_title("input image (sRGB)")
    ax[0, 1].imshow(xyz_to_srgb_display(sim["images"]["XYZ_t"], sc), origin="lower", extent=ext_w)
    ax[0, 1].set_title("design target in the LED gamut\n(incl. floor)")
    ax[0, 2].imshow(xyz_to_srgb_display(sim["images"]["XYZ_w"], sc), origin="lower", extent=ext_w)
    c = sim["colour"]
    ax[0, 2].set_title(f"ray-traced wall, three LEDs added\nCIEDE2000 mean {c['deltaE2000_mean']:.1f} "
                       f"(lit areas {c['deltaE2000_mean_lit']:.1f})")
    for k, (des, led) in enumerate(zip(designs, leds)):
        a = ax[1, k]
        ext_l = np.array(des.extent) * 1e3
        X, Y = np.meshgrid(des.xs, des.ys)
        A = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1)
        coef = np.linalg.lstsq(A, des.height.ravel(), rcond=None)[0]
        resid = des.height - (A @ coef).reshape(des.height.shape)
        im = a.imshow(resid * 1e6, origin="lower", extent=ext_l, cmap="viridis")
        plt.colorbar(im, ax=a, fraction=0.046, label="relief minus wedge [µm]")
        wedge = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
        ch = sim["channels"][k]
        a.set_title(f"{led.name} lens ({led.peak_nm:.0f} nm, n = {des.spec.n:.4f})\n"
                    f"wedge {wedge:.2f}°, block {ch['max_thickness_mm']:.1f} mm max, SSIM {ch['ssim']:.2f}")
        a.set_xlabel("x [mm]")
    for a in ax[0]:
        a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
    fig.suptitle(title); fig.tight_layout()
    p = os.path.join(outdir, "colour_overview.png"); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    im = ax[0].imshow(sim["images"]["dE"], origin="lower", extent=ext_w, cmap="magma", vmin=0,
                      vmax=np.percentile(sim["images"]["dE"], 99))
    plt.colorbar(im, ax=ax[0], fraction=0.046, label="CIEDE2000")
    ax[0].set_title("colour error map (traced vs target)")
    if "XYZ_misaligned" in sim["images"]:
        t = sim["tolerance"]
        ax[1].imshow(xyz_to_srgb_display(sim["images"]["XYZ_misaligned"], sc), origin="lower", extent=ext_w)
        ax[1].set_title(f"{t['case']}: green moves {t['green_shift_mm']:.2f} mm\nCIEDE2000 mean {t['deltaE2000_mean']:.1f}")
    for led, col in zip(leds, ["tab:red", "tab:green", "tab:blue"]):
        ax[2].plot(LAM, led.spectrum() / led.spectrum().max(), color=col,
                   label=f"{led.name} {led.peak_nm:.0f} nm, FWHM {led.fwhm_nm:.0f} nm")
    c3 = cmf(LAM)
    for j, lab in enumerate(["x̄", "ȳ", "z̄"]):
        ax[2].plot(LAM, c3[:, j] / c3.max(), "k", lw=0.8, ls=[":", "--", "-."][j], label=f"CIE {lab}")
    ax[2].set_xlim(380, 720); ax[2].set_xlabel("wavelength [nm]"); ax[2].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax[2].set_title("LED spectra assumed")
    fig.tight_layout(); p = os.path.join(outdir, "colour_checks.png"); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)
    return files
