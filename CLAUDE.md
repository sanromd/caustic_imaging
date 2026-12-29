# caustic_imaging: project rules

- Use SI units in code (metres, radians). Report lengths in mm or µm in figures and text.
- Keep every markdown paragraph on one line.
- Keep the ray trace in `caustic/trace.py` independent of the OT map. It must use only the height map and the source geometry.
- Run `python -m pytest -q tests` before you commit. Add a test for each new physical model.
- Commit only redistributable assets. Generated `.npy` and `.stl` files stay out of git.
- Label claims in reports as verified (run), recalled, or inferred.
