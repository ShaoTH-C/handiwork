"""Pick up a peg and put it into a hole that the camera sees up to 5 mm off."""

import numpy as np

import handiwork as hw

run = hw.run("insert", seed=1, clearance=1e-4, camera_error=5e-3)
print(run)

log = run.log
for state in np.unique(log.state):
    print(f"{hw.STATES[state]:<10}{(log.state == state).sum() / 1000:6.2f} s")
print(f"the camera was {np.hypot(*run.offset) * 1e3:.1f} mm off")
print(f"tip {-log.tip[-1, 2] * 1e3:.2f} mm deep, {np.hypot(*log.tip[-1, :2]) * 1e3:.3f} mm from the axis of the hole")
