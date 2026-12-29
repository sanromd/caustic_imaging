"""Regenerate the example results shown in the README.

Run all examples:            python scripts/run_examples.py
Run only grey or colour:     python scripts/run_examples.py grey|colour
Grey takes about 2.5 min and colour about 5 min on 4 CPU cores.
"""
import subprocess
import sys

GREY = [
    ["--builtin", "lineart", "--out", "results/lineart_collimated"],
    ["--builtin", "chart", "--out", "results/chart_collimated"],
    ["--builtin", "camera", "--out", "results/camera_collimated"],
    ["--builtin", "lineart", "--source", "point", "--source-distance", "0.3", "--out", "results/lineart_point_source"],
]
COLOUR = [
    ["--builtin", "colourchart", "--colour", "--out", "results/colourchart_rgb_collimated"],
    ["--builtin", "coffee", "--colour", "--out", "results/coffee_rgb_collimated"],
    ["--builtin", "colourchart", "--colour", "--source", "point", "--source-distance", "0.3",
     "--out", "results/colourchart_rgb_point_source"],
]
which = sys.argv[1] if len(sys.argv) > 1 else "all"
runs = (GREY if which in ("all", "grey") else []) + (COLOUR if which in ("all", "colour") else [])
for r in runs:
    print(">>", " ".join(r), flush=True)
    subprocess.run([sys.executable, "-m", "caustic", "design", *r, "--quiet"], check=True)
