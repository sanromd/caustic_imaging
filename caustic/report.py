"""Verification studies and figures for a lens design."""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import ndimage

from .lens import LensDesign
from .trace import trace_lens, irradiance, wall_extent, land
from .metrics import compare


def to_display(E, ref=None):
    """Linear irradiance -> sRGB-encoded 0..1 for viewing (same scale for all panels)."""
    ref = E if ref is None else ref
    s = np.percentile(ref, 99.7)
    c = np.clip(E / s, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def disk_kernel(diam_px):
    r = max(diam_px / 2, 1e-6)
    R = int(np.ceil(r)) + 1
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    # anti-aliased disk by 8x supersampling
    ss = 8
    yy, xx = np.mgrid[0:(2 * R + 1) * ss, 0:(2 * R + 1) * ss]
    yy = (yy + 0.5) / ss - R - 0.5; xx = (xx + 0.5) / ss - R - 0.5
    k = (np.hypot(xx, yy) <= r).reshape(2 * R + 1, ss, 2 * R + 1, ss).mean((1, 3))
    return k / k.sum()


def run_studies(des: LensDesign, rays_per_cell=4, defocus=(0.8, 0.9, 1.0, 1.1, 1.25),
                angular=(0.0, 1e-3, 3e-3, 9.3e-3), led=(0.0, 1e-3, 2e-3),
                abbe: float = 57.4, verbose=True):
    """Trace the design under several conditions and compare with the target."""
    spec = des.spec
    shape = des.height.shape
    ext = wall_extent(des)
    pix = (ext[1] - ext[0]) / shape[1]
    out = dict(images={}, metrics={})

    tr = trace_lens(des, rays_per_cell=rays_per_cell)
    E, fin = irradiance(tr, spec.throw, shape, ext)
    out["images"]["nominal"] = E
    m = compare(E, des.target)
    m["power_on_image"] = fin
    m.update(tr["budget"])
    out["metrics"]["nominal"] = m
    if verbose:
        print(f"[trace] nominal: r = {m['pearson']:.4f}, SSIM = {m['ssim']:.3f}, power on image {fin:.4f}")

    # defocus: same rays, different wall planes (image area scaled by D'/D for a magnified design)
    out["metrics"]["defocus"] = []
    out["images"]["defocus"] = []
    for f in defocus:
        Ef, _ = irradiance(tr, spec.throw * f, shape, ext)
        mm = compare(Ef, des.target); mm["D_ratio"] = f; mm["D_m"] = spec.throw * f
        out["metrics"]["defocus"].append(mm); out["images"]["defocus"].append(Ef)

    # finite source size
    out["metrics"]["source"] = []
    out["images"]["source"] = []
    if spec.source == "collimated":
        sizes = [("angular_diameter", a) for a in angular]
    else:
        sizes = [("source_diameter", s) for s in led]
    for key, val in sizes:
        if val == 0:
            Es = E
        else:
            trs = trace_lens(des, rays_per_cell=rays_per_cell, seed=1, **{key: val})
            Es, _ = irradiance(trs, spec.throw, shape, ext)
        mm = compare(Es, des.target)
        # geometric prediction of the blur: angular size of the source x throw
        ang = val if key == "angular_diameter" else val / spec.source_distance
        b = ang * spec.throw
        mm.update({key: val, "predicted_blur_mm": b * 1e3})
        if val > 0:
            Ep = ndimage.convolve(E, disk_kernel(b / pix), mode="nearest")
            mm["r_vs_disk_blur_model"] = compare(Es, Ep)["pearson"]
        out["metrics"]["source"].append(mm); out["images"]["source"].append(Es)

    # dispersion: Fraunhofer C (656 nm), d (588 nm), F (486 nm) from n_d and Abbe number
    dn = (spec.n - 1) / abbe
    n_C = spec.n - 0.30 * dn  # approximate split of n_F - n_C around n_d
    n_F = spec.n + 0.70 * dn
    rgb, trs = [], []
    for nn in (n_C, spec.n, n_F):
        trc = trace_lens(des, n=nn, rays_per_cell=max(2, rays_per_cell // 2), seed=2)
        Ec, _ = irradiance(trc, spec.throw, shape, ext)
        rgb.append(Ec); trs.append(trc)
    out["images"]["rgb"] = np.stack(rgb, -1)
    # lateral colour: same launched rays traced at n_C and n_F, compare wall hits
    common, iC, iF = np.intersect1d(trs[0]["idx"], trs[2]["idx"], return_indices=True)
    xC, yC = land(trs[0], spec.throw); xF, yF = land(trs[2], spec.throw)
    sep = np.hypot(xC[iC] - xF[iF], yC[iC] - yF[iF])
    out["metrics"]["dispersion"] = dict(n_C=n_C, n_d=spec.n, n_F=n_F, abbe=abbe,
                                        max_lateral_colour_mm=float(sep.max() * 1e3),
                                        rms_lateral_colour_mm=float(np.sqrt((sep**2).mean()) * 1e3),
                                        r_red_vs_blue=compare(rgb[0], rgb[2])["pearson"])
    return out


def make_figures(des: LensDesign, studies: dict, outdir: str, original=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    spec = des.spec
    ext_w = np.array(wall_extent(des)) * 1e3
    ext_l = np.array(des.extent) * 1e3
    E = studies["images"]["nominal"]
    T = des.target
    m = studies["metrics"]["nominal"]
    files = []

    # ---- overview -----------------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
    src = original if original is not None else T
    ax[0].imshow(to_display(src / src.mean()), cmap="gray", origin="lower", extent=ext_w, vmin=0, vmax=1)
    ax[0].set_title("target image (linear irradiance,\nshown sRGB-encoded)")
    hmap = ax[1].imshow((des.height - des.height.min()) * 1e6, origin="lower", extent=ext_l, cmap="viridis")
    plt.colorbar(hmap, ax=ax[1], fraction=0.046, label="relief above lowest point [µm]")
    ax[1].set_title(f"exit surface, PV {des.info['relief_pv_mm']*1e3:.0f} µm,\nmax slope {des.info['max_slope_deg']:.2f}°")
    ax[2].imshow(to_display(E, T), cmap="gray", origin="lower", extent=ext_w, vmin=0, vmax=1)
    ax[2].set_title(f"ray-traced wall image at D = {spec.throw:.2f} m\nr = {m['pearson']:.3f}, SSIM = {m['ssim']:.3f}")
    lim = np.percentile(np.abs(E - T), 99.5)
    dm = ax[3].imshow(E - T, cmap="RdBu_r", origin="lower", extent=ext_w, vmin=-lim, vmax=lim)
    plt.colorbar(dm, ax=ax[3], fraction=0.046, label="traced − design target [× mean]")
    ax[3].set_title("residual (design target includes floor)")
    for a in ax:
        a.set_xlabel("x [mm]"); a.set_ylabel("y [mm]")
    fig.suptitle(title or f"caustic lens: {spec.lens_size*1e3:.0f} mm, n = {spec.n}, source = {spec.source}")
    fig.tight_layout(); p = os.path.join(outdir, "overview.png"); fig.savefig(p, dpi=110); plt.close(fig); files.append(p)

    # ---- defocus ------------------------------------------------------------
    dfm = studies["metrics"]["defocus"]
    fig, ax = plt.subplots(1, len(dfm), figsize=(3.6 * len(dfm) + 0.4, 3.9), squeeze=False); ax = ax[0]
    for a, img, mm in zip(ax, studies["images"]["defocus"], dfm):
        a.imshow(to_display(img, T), cmap="gray", origin="lower", extent=ext_w, vmin=0, vmax=1)
        a.set_title(f"D = {mm['D_m']:.2f} m ({mm['D_ratio']:.2f} D)\nSSIM {mm['ssim']:.2f}, r {mm['pearson']:.2f}")
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("defocus: wall moved, lens unchanged"); fig.tight_layout()
    p = os.path.join(outdir, "defocus.png"); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)

    # ---- source size --------------------------------------------------------
    sm = studies["metrics"]["source"]
    fig, ax = plt.subplots(1, len(sm), figsize=(3.6 * len(sm) + 0.4, 3.9), squeeze=False); ax = ax[0]
    for a, img, mm in zip(ax, studies["images"]["source"], sm):
        a.imshow(to_display(img, T), cmap="gray", origin="lower", extent=ext_w, vmin=0, vmax=1)
        if "angular_diameter" in mm:
            lab = f"source {mm['angular_diameter']*1e3:.1f} mrad"
        else:
            lab = f"LED Ø {mm['source_diameter']*1e3:.1f} mm at {spec.source_distance*1e3:.0f} mm"
        a.set_title(f"{lab}\nblur ≈ {mm['predicted_blur_mm']:.1f} mm, SSIM {mm['ssim']:.2f}")
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("finite source size"); fig.tight_layout()
    p = os.path.join(outdir, "source_size.png"); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)

    # ---- dispersion and convergence ----------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    rgb = studies["images"]["rgb"]
    ax[0].imshow(to_display(rgb, rgb), origin="lower", extent=ext_w)
    dmx = studies["metrics"]["dispersion"]
    ax[0].set_title(f"white light (C, d, F lines), Abbe {dmx['abbe']:.0f}\nC-F lateral colour: rms {dmx['rms_lateral_colour_mm']:.2f} mm, max {dmx['max_lateral_colour_mm']:.2f} mm")
    ax[1].semilogy(des.ot_history, ".-")
    ax[1].set_xlabel("BFM iteration"); ax[1].set_ylabel("misplaced mass fraction (solver grid)")
    ax[1].set_title("optimal transport convergence"); ax[1].grid(alpha=0.3)
    j = des.height.shape[0] // 2
    ax[2].plot(des.xs * 1e3, (des.height[j] - des.back_face_z) * 1e3, label="thickness along y = 0")
    ax[2].set_xlabel("x [mm]"); ax[2].set_ylabel("block thickness [mm]"); ax[2].grid(alpha=0.3)
    ax[2].set_title("lens profile (centre row)")
    fig.tight_layout(); p = os.path.join(outdir, "dispersion_convergence.png"); fig.savefig(p, dpi=100); plt.close(fig); files.append(p)
    return files


def write_report(des: LensDesign, studies: dict, outdir: str, extra: dict | None = None):
    rep = dict(spec=des.spec.to_dict(), lens=des.info, metrics=studies["metrics"])
    if extra:
        rep.update(extra)
    p = os.path.join(outdir, "report.json")
    with open(p, "w") as f:
        json.dump(rep, f, indent=2, default=float)
    np.save(os.path.join(outdir, "height_m.npy"), des.height)
    np.save(os.path.join(outdir, "wall_irradiance.npy"), studies["images"]["nominal"])
    np.save(os.path.join(outdir, "design_target.npy"), des.target)
    return p
