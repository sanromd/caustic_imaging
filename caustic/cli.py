"""Command line interface.

Examples
--------
python -m caustic design photo.jpg --out results/photo
python -m caustic design --builtin lineart --lens-size 0.05 --throw 1.0 --out results/lineart
python -m caustic design logo.png --source point --source-distance 0.3 --stl --out results/logo
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .lens import LensSpec, design_lens
from .targets import load_image, builtin_target, BUILTIN_TARGETS
from .report import run_studies, make_figures, write_report
from .stl import write_stl


def build_parser():
    p = argparse.ArgumentParser(prog="caustic", description="Design and ray-trace a refractive caustic lens.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design", help="design a lens for an image and verify it by ray tracing")
    d.add_argument("image", nargs="?", help="image file (PNG, JPEG, TIFF, BMP, ...); colour is converted to luminance")
    d.add_argument("--builtin", choices=sorted(BUILTIN_TARGETS), help="use a built-in test target instead of a file")
    d.add_argument("--out", default="results/run", help="output directory")
    d.add_argument("--resolution", type=int, default=256, help="solver cells along the longer image side")
    d.add_argument("--lens-size", type=float, default=0.05, help="longer side of the lens [m]")
    d.add_argument("--target-size", type=float, default=None, help="longer side of the wall image [m] (default: lens size)")
    d.add_argument("--n", type=float, default=1.49, help="refractive index (default 1.49, PMMA)")
    d.add_argument("--abbe", type=float, default=57.4, help="Abbe number for the dispersion check")
    d.add_argument("--throw", type=float, default=1.0, help="lens-to-wall distance D [m]")
    d.add_argument("--min-thickness", type=float, default=0.003, help="thinnest point of the block [m]")
    d.add_argument("--source", choices=["collimated", "point"], default="collimated")
    d.add_argument("--source-distance", type=float, default=0.3, help="LED to back face distance for --source point [m]")
    d.add_argument("--floor", type=float, default=0.05, help="light added to black areas, fraction of mean (keeps the surface smooth)")
    d.add_argument("--gamma", choices=["srgb", "linear"], default="srgb", help="decode sRGB to linear light (default) or use values as is")
    d.add_argument("--invert", action="store_true", help="swap black and white")
    d.add_argument("--rays-per-cell", type=int, default=4, help="s: s*s rays per solver cell in the trace")
    d.add_argument("--no-studies", action="store_true", help="skip defocus, source-size and dispersion traces")
    d.add_argument("--stl", action="store_true", help="also write lens.stl (mm)")
    d.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd != "design":
        return
    if (args.image is None) == (args.builtin is None):
        raise SystemExit("give either an image path or --builtin NAME")
    t0 = time.time()
    if args.builtin:
        target = builtin_target(args.builtin, args.resolution)
        name = args.builtin
    else:
        target = load_image(args.image, args.resolution, gamma=args.gamma, invert=args.invert)
        name = os.path.basename(args.image)
    spec = LensSpec(lens_size=args.lens_size, target_size=args.target_size, n=args.n, throw=args.throw,
                    min_thickness=args.min_thickness, source=args.source,
                    source_distance=args.source_distance, resolution=args.resolution, floor=args.floor)
    des = design_lens(target, spec, verbose=not args.quiet)
    t1 = time.time()
    os.makedirs(args.out, exist_ok=True)
    if args.no_studies:
        studies = run_studies(des, rays_per_cell=args.rays_per_cell, defocus=(1.0,), angular=(0.0,), led=(0.0,),
                              abbe=args.abbe, verbose=not args.quiet)
    else:
        studies = run_studies(des, rays_per_cell=args.rays_per_cell, abbe=args.abbe, verbose=not args.quiet)
    t2 = time.time()
    figs = make_figures(des, studies, args.out, original=target, title=f"{name}: {spec.lens_size*1e3:.0f} mm lens, "
                        f"n = {spec.n}, D = {spec.throw} m, {spec.source} source")
    extra = dict(input=name, timing_s=dict(design=t1 - t0, trace=t2 - t1))
    if args.stl:
        ntri = write_stl(os.path.join(args.out, "lens.stl"), des)
        extra["stl_triangles"] = ntri
    rep = write_report(des, studies, args.out, extra)
    if not args.quiet:
        i = des.info; m = studies["metrics"]["nominal"]
        print(f"[done] relief {i['relief_pv_mm']:.3f} mm, max slope {i['max_slope_deg']:.2f} deg, "
              f"block {i['max_thickness_mm']:.2f} mm max; traced r = {m['pearson']:.4f}, SSIM = {m['ssim']:.3f}")
        print(f"[done] wrote {rep} and {len(figs)} figures in {args.out} ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
