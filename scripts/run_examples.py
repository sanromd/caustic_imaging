"""Regenerate the example results shown in the README (about 3 min on 4 CPU cores)."""
import subprocess
import sys

RUNS = [
    ["--builtin", "lineart", "--out", "results/lineart_collimated"],
    ["--builtin", "chart", "--out", "results/chart_collimated"],
    ["--builtin", "camera", "--out", "results/camera_collimated"],
    ["--builtin", "lineart", "--source", "point", "--source-distance", "0.3", "--out", "results/lineart_point_source"],
]
for r in RUNS:
    print(">>", " ".join(r), flush=True)
    subprocess.run([sys.executable, "-m", "caustic", "design", *r, "--quiet"], check=True)
