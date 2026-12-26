"""A board and a part of your own: a 12 mm pin, 50 mm long, into a hole with 0.02 mm of clearance and a chamfer."""

import handiwork as hw

scene = {
    "board": {"pose": [0.50, 0.05, 0, 1, 0, 0, 0], "size": [0.25, 0.20, 0.01]},
    "fixtures": [
        {"name": "bore", "kind": "hole", "at": [0.0, 0.02], "radius": 6e-3, "clearance": 2e-5, "chamfer": 5e-4, "depth": 0.02},
    ],
    "parts": [{"name": "pin", "kind": "peg", "radius": 6e-3, "length": 0.05, "pose": [0.45, -0.22, 0, 1, 0, 0, 0]}],
}
for seed in range(1, 4):
    print(hw.run({"scene": scene}, seed, camera_error=4e-3))
