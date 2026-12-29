"""Command line interface.

Examples
--------
python -m caustic design photo.jpg --out results/photo
python -m caustic design --builtin lineart --lens-size 0.05 --throw 1.0 --out results/lineart
python -m caustic design logo.png --source point --source-distance 0.3 --stl --out results/logo
python -m caustic design photo.jpg --colour --out results/photo_colour
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .lens import LensSpec, design_lens
from .targets import load_image, load_image_rgb, builtin_target, builtin_target_rgb, BUILTIN_TARGETS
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
    d.add_argument("--colour", "--color", dest="colour", action="store_true",
                   help="colour mode: three lenses lit by red, green and blue LEDs (default: one lens, luminance)")
    d.add_argument("--led-red", default="625,20", help="red LED peak and FWHM [nm], e.g. 625,20")
    d.add_argument("--led-green", default="525,35", help="green LED peak and FWHM [nm]")
    d.add_argument("--led-blue", default="460,25", help="blue LED peak and FWHM [nm]")
    d.add_argument("--lens-pitch", type=float, default=None, help="centre spacing of the three colour lenses [m] (default: lens size + 5 mm)")
    d.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd != "design":
        return
    if (args.image is None) == (args.builtin is None):
        raise SystemExit("give either an image path or --builtin NAME")
    if args.colour:
        return _main_colour(args)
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


def _parse_led(name, txt):
    from .colour import LED
    peak, fwhm = (float(v) for v in txt.split(","))
    return LED(name, peak, fwhm)


def _main_colour(args):
    from .colour import design_colour, simulate_colour, colour_figures
    t0 = time.time()
    if args.builtin:
        rgb = builtin_target_rgb(args.builtin, args.resolution); name = args.builtin
    else:
        rgb = load_image_rgb(args.image, args.resolution, gamma=args.gamma, invert=args.invert)
        name = os.path.basename(args.image)
    leds = (_parse_led("red", args.led_red), _parse_led("green", args.led_green), _parse_led("blue", args.led_blue))
    spec = LensSpec(lens_size=args.lens_size, target_size=args.target_size, n=args.n, throw=args.throw,
                    min_thickness=args.min_thickness, source=args.source,
                    source_distance=args.source_distance, resolution=args.resolution, floor=args.floor)
    cd = design_colour(rgb, spec, leds=leds, abbe=args.abbe, pitch=args.lens_pitch, verbose=not args.quiet)
    t1 = time.time()
    sim = simulate_colour(cd, rays_per_cell=args.rays_per_cell, tolerance=not args.no_studies, verbose=not args.quiet)
    t2 = time.time()
    os.makedirs(args.out, exist_ok=True)
    figs = colour_figures(cd, sim, args.out, original_rgb=rgb,
                          title=f"{name}: three {spec.lens_size*1e3:.0f} mm lenses at {cd['pitch']*1e3:.0f} mm pitch, "
                                f"D = {spec.throw} m, {spec.source} LEDs")
    rep = dict(input=name, mode="colour", spec=spec.to_dict(), pitch_m=cd["pitch"], abbe=cd["abbe"],
               leds=[dict(name=l.name, peak_nm=l.peak_nm, fwhm_nm=l.fwhm_nm) for l in leds],
               gamut=cd["gamut"], channels=sim["channels"], colour=sim["colour"],
               tolerance=sim.get("tolerance"), timing_s=dict(design=t1 - t0, trace=t2 - t1))
    for des, led in zip(cd["designs"], leds):
        np.save(os.path.join(args.out, f"height_{led.name}_m.npy"), des.height)
        if args.stl:
            write_stl(os.path.join(args.out, f"lens_{led.name}.stl"), des)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    if not args.quiet:
        c = sim["colour"]
        print(f"[done] CIEDE2000 mean {c['deltaE2000_mean']:.2f} (lit areas {c['deltaE2000_mean_lit']:.2f}); "
              f"wrote {len(figs)} figures and report.json in {args.out} ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
