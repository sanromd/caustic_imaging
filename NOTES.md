# NOTES

## Handoff

- **Goal:** Design a refractive caustic lens for any input image. Verify the lens with an independent exact ray trace.
- **Status:** Version 0.2.0 adds colour mode (three lenses for red, green, and blue LEDs). Greyscale mode is the default. Ten tests pass.
- **Completed work (evidence):** BFM optimal transport solver (`caustic/ot.py`). Exact Snell surface design with least-squares integration (`caustic/lens.py`). Forward trace with defocus, source size, and dispersion studies (`caustic/trace.py`, `caustic/report.py`). Four examples in `results/` give traced r = 0.980–0.990 and SSIM = 0.845–0.865 at 256 × 256. Colour mode (`caustic/colour.py`) gives CIEDE2000 3.0–3.2 mean in lit areas and registration of 0.035 mm or less for three examples.
- **Failed approaches:** Splatting the pushforward with one sample per cell stalled BFM at 12.6 % misplaced mass, because expanding cells left holes. Supersampling the cells fixed this. A c-transform on a 2× or 4× refined grid made BFM diverge (error rose from 8.5 % to 15 %); the default is no refinement.
- **Open issues:** Colour registration is sensitive to alignment: 1 mrad beam tilt moves a channel 1 mm at D = 1 m. Faint streaks in dark regions where the map stretches the floor. Fresnel loss, scattering, and diffraction are not modelled. The STL export is not checked in a slicer.
- **Assumptions:** n = 1.49 and Abbe number 57.4 (PMMA, recalled). The point source is an on-axis Lambertian LED behind a flat back face. The target floor is 5 % of the mean irradiance. Default LEDs: 625/20, 525/35, 460/25 nm peak/FWHM (recalled, typical values).
- **Next steps:** Add tilted outer lenses as an option to remove the 6° wedge. Measure a real phone LED pattern and feed it as the source density. Add Fresnel transmission to the trace. Check the STL in a slicer before a print.

## Journal

- 2026-12-29: First version. BFM solver, exact Snell design, ray-trace verification, any-image CLI, examples, and tests.
- 2026-12-29: Merged version 0.1.0 into main. Added colour mode with three off-axis lenses, CIE colorimetry, LED-band dispersion, and an alignment test.
