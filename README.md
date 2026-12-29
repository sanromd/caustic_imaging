# caustic_imaging

Design a clear refractive block whose freeform surface turns a beam of light into a chosen image on a wall, then check the design with an independent ray trace.

![line-art lens, collimated light](results/lineart_collimated/overview.png)

## How it works

A thin slab with exit surface h(x, y) deflects a ray by an angle of about (n − 1)∇h, so a ray that leaves the lens at x lands on the wall at T(x). Energy conservation for each small patch gives I_src(x) = I_target(T(x)) · det ∇T(x). If T is the gradient of a convex potential, T = ∇Φ, this is a Monge–Ampère equation, and its solution is the quadratic-cost optimal transport (OT) map from the source irradiance to the target irradiance. A gradient map has no curl, so the slope field it asks for is integrable into a real surface.

The code does this in three steps:

1. **Transport map.** `caustic/ot.py` solves the quadratic OT problem on a pixel grid with the back-and-forth method (BFM) of Jacobs and Léger (2020). BFM does gradient ascent on the Kantorovich dual in the H¹ metric and alternates between the source and target potentials with c-transforms. The c-transforms are exact discrete Legendre transforms (linear-time algorithm of Lucet, compiled with numba; a brute-force NumPy fallback runs without numba). I chose BFM because it handles high-contrast targets with large density ratios, converges in about 30 iterations here, and its output is a gradient map by construction. Ferraro-style mesh relaxation is simpler but does not guarantee a curl-free map.
2. **Surface.** `caustic/lens.py` takes the wall point T(x) for each exit point, forms the exact exit direction d from (x, h(x)) to (T(x), D), and uses the vector form of Snell's law, n·i − d ∥ N, to get the surface normal. No paraxial approximation is used here. The slopes are integrated into h by a least-squares Poisson solve (DCT, Neumann boundary). Because h appears in d, this repeats four times. For a point source (phone flashlight), the incident direction i inside the glass comes from exact refraction at the flat back face, and the source irradiance on the exit surface comes from the Jacobian of the back-face-to-exit-surface ray map; the OT and surface steps repeat three times so that this field matches the final relief.
3. **Verification.** `caustic/trace.py` does not use the OT map. It fits a bicubic spline to the height map, launches jittered rays (16 per solver cell by default), refracts them at both faces with the vector Snell law, intersects the curved exit surface iteratively, and histograms the wall hits. The wall image is then compared with the design target (Pearson r, SSIM, NRMSE). The same trace runs with the wall moved (defocus), with a finite source (angular size for collimated light, LED diameter for a point source), and at the C, d, and F wavelengths (dispersion).

## Install (Fedora, micromamba)

1. Clone the repository: `git clone https://github.com/sanromd/caustic_imaging && cd caustic_imaging`
2. Create the environment: `micromamba create -f environment.yml`
3. Activate the environment: `micromamba activate caustic`
4. Run the tests: `python -m pytest -q tests`

The code runs on the CPU. numba uses all cores for the Legendre transforms. The RTX 4090 is not used; at 256 × 256 a full design and verification takes about 30 s on 4 cores, so a GPU port is not needed at this size.

## Use any image

```bash
python -m caustic design photo.jpg --out results/photo
python -m caustic design logo.png --lens-size 0.06 --target-size 0.12 --throw 1.5 --n 1.52 --out results/logo
python -m caustic design logo.png --source point --source-distance 0.3 --stl --out results/logo_phone
python -m caustic design --builtin chart --out results/chart
```

The input can be any format that Pillow reads (PNG, JPEG, TIFF, BMP, WebP, 16-bit greyscale), any size, and any aspect ratio. Colour is decoded from sRGB to linear light and converted to luminance with Rec. 709 weights, because wall irradiance is linear in power. Use `--gamma linear` if the pixel values already are irradiance. Transparent pixels become black. The image is resampled so that its longer side has `--resolution` pixels; the lens and the wall image keep the aspect ratio of the input.

| Option | Default | Meaning |
|---|---|---|
| `--lens-size` | 0.05 m | longer side of the lens aperture |
| `--target-size` | lens size | longer side of the wall image (values above the lens size make a diverging lens) |
| `--throw` | 1.0 m | distance from the exit surface to the wall, D |
| `--n` | 1.49 | refractive index (PMMA near 589 nm) |
| `--abbe` | 57.4 | Abbe number for the dispersion check |
| `--min-thickness` | 0.003 m | thinnest point of the block |
| `--source` | collimated | `collimated` or `point` (Lambertian LED on axis) |
| `--source-distance` | 0.3 m | LED to back face, for `--source point` |
| `--resolution` | 256 | solver cells along the longer side |
| `--floor` | 0.05 | light added to dark areas, as a fraction of the mean irradiance |
| `--gamma` | srgb | `srgb` decodes the file to linear light; `linear` uses the values as they are |
| `--invert` | off | swap black and white |
| `--rays-per-cell` | 4 | s, so s × s rays per cell in the trace |
| `--stl` | off | also write `lens.stl` (mm, closed solid, flat face is the entrance) |
| `--no-studies` | off | skip the defocus, source-size, and dispersion traces (colour mode: skip the alignment test) |
| `--colour` | off | colour mode: three lenses, one each for a red, green, and blue LED (see below) |
| `--led-red`, `--led-green`, `--led-blue` | 625,20; 525,35; 460,25 | LED peak wavelength and FWHM in nm |
| `--lens-pitch` | lens size + 5 mm | centre spacing of the three colour lenses |

Each run writes `overview.png`, `defocus.png`, `source_size.png`, `dispersion_convergence.png`, `report.json` (all numbers), `height_m.npy` (exit surface in metres, zero mean), `wall_irradiance.npy`, and `design_target.npy`. Row 0 of the arrays is the bottom of the image (−y). The back face is at `min(h) − min_thickness`.

From Python:

```python
from caustic import LensSpec, design_lens, load_image, trace_lens, irradiance
target = load_image("photo.jpg", resolution=256)
des = design_lens(target, LensSpec(lens_size=0.05, throw=1.0, n=1.49))
print(des.info)  # relief, slopes, thickness, OT convergence
```

## Colour images

Black-and-white and colour photos both work in the default mode: the photo is converted to luminance and one lens projects it in the colour of the lamp. One clear lens cannot project a colour image. It only steers light and does not filter it, so every point on the wall receives the same spectrum and only the brightness changes. Each surface point also has only two free parameters (the slopes in x and y), but a colour image needs three independent channel maps.

`--colour` uses three lenses side by side along x, one for each of a red, a green, and a blue LED (or a white source behind a colour filter). Each lens gets its own target, and the outer lenses carry a prism wedge so that all three images land on the same area of the wall, where the colours add.

```bash
python -m caustic design photo.jpg --colour --out results/photo_colour
python -m caustic design photo.jpg --colour --source point --source-distance 0.3 --stl --out results/photo_colour_leds
```

How the channels are made (`caustic/colour.py`):

1. The image is decoded to linear sRGB and converted to CIE XYZ.
2. The CIE 1931 colour matching functions (multi-lobe Gaussian fit of Wyman, Sloan, and Shirley, 2013) give the XYZ of each LED spectrum, which is modelled as a Gaussian with the given peak and FWHM.
3. Each pixel is solved for the three LED powers that reproduce its XYZ. A negative power means that the colour is outside the LED gamut; it is clipped and the clipped fraction is reported. With the default LEDs, all sRGB colours are inside the gamut.
4. Each power map is the target of one lens. Each lens is designed at its LED's peak wavelength, with n from a Cauchy fit through `--n` at 587.6 nm and `--abbe`. The relative LED powers that the image needs are reported as `power_share`.
5. The trace integrates each LED's spectrum at five wavelengths, adds the three wall images in XYZ, and compares them with the target using CIEDE2000 (ΔE₀₀; about 2 is just noticeable side by side). It also measures the registration of each channel by phase correlation, the spread across each LED band (the same rays traced at peak − FWHM/2 and peak + FWHM/2), and the effect of a 1 mrad beam tilt (collimated) or a 1 mm LED offset (point source) on the green channel.

The default LED wavelengths and widths are typical values for RGB LEDs (recalled, medium confidence). Measure your LEDs and pass the real values with `--led-red`, `--led-green`, and `--led-blue`.

Results for three 50 mm lenses at 55 mm pitch, D = 1 m, n_d = 1.49, Abbe 57.4 (verified, `results/*rgb*/report.json`):

| Example | ΔE₀₀ mean, lit areas | ΔE₀₀ median, lit areas | ΔE₀₀ mean, all | Registration (worst channel) | LED band spread rms (R, G, B) | Max thickness (outer, centre) |
|---|---|---|---|---|---|---|
| Colour chart, collimated LEDs | 3.2 | 1.8 | 8.8 | 0.035 mm | 0.08, 0.03, 0.25 mm | 9.0, 3.6 mm |
| Coffee photo (CC0), collimated LEDs | 3.2 | 2.4 | 4.6 | 0.010 mm | 0.09, 0.02, 0.26 mm | 8.8, 3.3 mm |
| Colour chart, LEDs 0.3 m behind the lenses | 3.0 | 1.7 | 8.2 | 0.028 mm | 0.13, 0.30, 0.42 mm | 11.2, 7.5 mm |

"Lit areas" are pixels brighter than 10 % of white. The all-pixel mean is dominated by the dark background, where the 5 % floor is noisy and slightly tinted, and where a small absolute error is a large ΔE₀₀. Each channel alone matches its target at r = 0.988–0.992.

![colour photo](results/coffee_rgb_collimated/colour_overview.png)

Findings:

- Alignment is the main practical risk. A 1 mrad tilt of the green beam moves the green image by 1.0 mm on the wall and raises the mean ΔE₀₀ from 8.8 to 11.4 (chart) and from 4.6 to 11.8 (photo). For the LED version, a 1 mm LED offset moves the green image by 3.25 mm, which is D/L_s = 3.3 times the offset, and raises the mean ΔE₀₀ from 8.2 to 17.5. So the LEDs must sit within about 0.1–0.3 mm of the lens axes for sub-millimetre registration (inferred from the same scaling).
- The outer lenses need a wedge of about 6.3–6.5° to send their light 55 mm sideways, which makes them 8.7–9.0 mm thick instead of 3.3–3.6 mm. Tilting the outer lenses instead would remove most of the wedge.
- Dispersion within each LED band is small for the centre lens and largest for the blue outer lens (0.25 mm rms collimated, 0.42 mm rms with LEDs), because the spread scales with Δn/(n − 1) times the total deflection.
- For the coffee photo, the red LED carries 57 % of the radiant power, green 32 %, and blue 11 %. The LEDs must be driven at these ratios, or the image colour balance shifts.

![colour checks](results/colourchart_rgb_collimated/colour_checks.png)

## Example results

All four examples use a 50 mm square lens, a 50 mm square wall image, n = 1.49, D = 1.0 m, a 256 × 256 grid, a 5 % floor, and 1 048 576 traced rays. Regenerate them with `python scripts/run_examples.py grey` (about 2.5 min). The numbers come from `results/*/report.json` (verified: computed by the code in this repository).

| Example | Relief PV | Max slope | Max thickness | Traced r | Traced SSIM | Power on image |
|---|---|---|---|---|---|---|
| Line art, collimated | 0.41 mm | 1.43° | 3.41 mm | 0.982 | 0.865 | 99.99 % |
| Test chart, collimated | 0.70 mm | 1.90° | 3.70 mm | 0.980 | 0.855 | 99.4 % |
| Photo ("camera", CC0), collimated | 1.03 mm | 1.99° | 4.03 mm | 0.990 | 0.845 | 99.8 % |
| Line art, LED 0.3 m behind the lens | 4.58 mm | 13.6° | 7.58 mm | 0.982 | 0.864 | 98.0 % |

The collimated lenses need little relief because the image has the same size as the lens: light only moves within the 50 mm square. The point-source lens must also stop the beam from spreading (the edge rays arrive at about 0.083 rad), so it is a strong positive lens with the image relief on top. In that case 2.0 % of the light that enters the back face leaves through the side walls.

![photo target](results/camera_collimated/overview.png)

### Defocus

The image is sharp only near the design distance. With the lens unchanged, the line-art SSIM against the target drops from 0.86 at D to 0.53 at 0.9 D and 0.69 at 1.1 D, and to 0.40 at 0.8 D and 0.64 at 1.25 D. The other targets show the same drop.

![defocus](results/lineart_collimated/defocus.png)

### Finite source size

A source that subtends an angle α blurs the wall image by about α·D. The trace confirms this: the traced image matches the point-source image convolved with a uniform disk of diameter α·D with r = 0.987–0.995 for the line art. For collimated light, 1 mrad gives 1 mm of blur, and the Sun (9.3 mrad) gives 9.3 mm, which erases most of a 50 mm image. For the phone-flash case, a 1 mm LED at 0.3 m gives 3.3 mm and a 2 mm LED gives 6.7 mm of blur. This is the main reason that phone-flash caustics look grainy, and it argues for a small LED, a long source distance, or a short throw.

![source size, LED](results/lineart_point_source/source_size.png)

### Dispersion

With an Abbe number of 57.4, the C and F lines are deflected about 1.7 % differently. For the collimated lenses the C–F separation on the wall is 0.11–0.14 mm rms (0.3 mm max), which is below the 0.2 mm pixel. For the point-source lens it is 1.3 mm rms (2.1 mm max), because that lens bends every ray much more; the colour fringes are visible.

![dispersion, point source](results/lineart_point_source/dispersion_convergence.png)

## Checks

`tests/test_physics.py` (all pass):

- Vector Snell refraction matches n₁ sin θ₁ = n₂ sin θ₂ and reports total internal reflection past the critical angle.
- The slope integrator recovers a known surface to 0.2 % of its peak-to-valley.
- The numba Legendre transform equals the brute-force transform.
- A uniform target gives a flat lens (relief < 1 µm).
- A uniform target magnified 2× gives the paraxial paraboloid h = (M − 1) r² / (2 D (n − 1)) within 2 %, and the trace spreads the light uniformly over the larger square (std/mean < 5 %, > 99 % of the power on the image).
- Energy is conserved in the trace: no rays are lost in the collimated case, and the histogram sum equals the power that lands on the image.

`tests/test_colour.py` (all pass):

- The colour matching functions give the equal-energy white point x = y = 1/3 within 0.005.
- The Cauchy index fit returns n_d at 587.6 nm and the given Abbe number.
- The LED powers reproduce the XYZ of random sRGB colours to 1e-10, with no colours outside the default LED gamut.
- An off-axis lens with a uniform target is the exact Snell prism (mean slope within 2 %), and its traced light lands uniformly on the shared image area (std/mean < 5 %, > 99 % of the power).

Each `report.json` also gives the OT misplaced-mass fraction at the end (3–7.5 % on the 256 grid, mostly pixel-scale error at sharp edges; for the chart it falls to 3.5 % at 512, and r rises from 0.980 to 0.990), and the RMS slope residual after integration (0.07–0.2 mrad, the part of the requested slope field that was not exactly curl-free).

## Limitations

- Fresnel reflection (about 4 % per face near normal incidence), absorption, and scattering from print layers are not modelled. The power numbers are relative to the light that enters the glass.
- The 5 % floor is a design choice: a target with zero irradiance makes the map discontinuous and the surface creased. The floor appears as a dim background with faint streaks where the map stretches dark regions (visible in the line-art trace). Lower it with `--floor` and inspect the slopes.
- Resolution: the surface is defined on the solver grid (0.2 mm pixels for 50 mm at 256). Features smaller than about two pixels are blurred; the edges of the star and the waves show this.
- The point-source model is an on-axis Lambertian emitter behind a flat back face. A real phone LED has a phosphor area of about 1–2 mm (recalled, medium confidence) and a lens of its own. Measure the real emission pattern before you design for a specific phone.
- Diffraction is ignored. For a 0.2 mm feature on the lens and 550 nm light, the diffraction angle is about 2.8 mrad, so about 2.8 mm at 1 m (inferred, order of magnitude). This is comparable to the geometric blur of a small LED and limits how fine the detail can be.
- The STL export was not checked in a slicer or printed.
- Colour mode assumes Gaussian LED spectra, perfect colour filters, and a display white of D65. The ΔE₀₀ values compare the simulated wall with the target in the same exposure; they do not include the wall's own colour or the room light.

## References

These were recalled, not checked against the sources.

- M. Jacobs and F. Léger, "A fast approach to optimal transport: the back-and-forth method", Numerische Mathematik 146, 513–544 (2020).
- Y. Lucet, "Faster than the fast Legendre transform, the linear-time Legendre transform", Numerical Algorithms 16, 171–185 (1997).
- Y. Schwartzburg, R. Testuz, A. Tagliasacchi, and M. Pauly, "High-contrast computational caustic design", ACM Transactions on Graphics 33(4), SIGGRAPH 2014.
- M. Ferraro, "Hiding images in plastic" (blog post, 2021).
- C. Wyman, P.-P. Sloan, and P. Shirley, "Simple analytic approximations to the CIE XYZ color matching functions", Journal of Computer Graphics Techniques 2(2), 1–11 (2013).

The "camera" and "coffee" photographs come from scikit-image, which lists them as CC0 (photographers Lav Varshney and Rachel Michetti); "chelsea" is also CC0 (Stefan van der Walt). The line art, the test chart, and the colour chart are generated by `caustic/targets.py`. The code is released under the Unlicense.
