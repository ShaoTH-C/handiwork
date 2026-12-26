"""The belief next to a spiral, on the same seeds."""

import numpy as np

import handiwork as hw

SEEDS = range(1001, 1009)  # the skills and the spiral were tuned on the first 100

print("search  clearance   in     time    path")
for clearance in (5e-4, 1e-4):
    for search in ("belief", "spiral"):
        options = {"search": search, "clearance": clearance, "camera_error": 5e-3, "scatter": True, "log": False}
        runs = [hw.run("insert", seed, **options) for seed in SEEDS]
        good = [r for r in runs if r.ok]
        time, path = np.median([[r.time, r.path * 1e3] for r in good], axis=0)
        print(f"{search}  {clearance * 1e3:6.2f} mm  {len(good)}/{len(runs)}  {time:4.1f} s  {path:4.0f} mm")
