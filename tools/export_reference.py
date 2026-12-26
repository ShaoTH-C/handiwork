"""Dynamics of random arm states from MuJoCo, for the tests of hw-arm."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).parents[1]


def sample(m, d, rng):
    q, qd = rng.uniform(*m.jnt_range[:7].T), rng.uniform(-2, 2, 7)
    d.qpos[:] = np.r_[q, 0.02, 0.02]
    d.qvel[:] = np.r_[qd, 0, 0]
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    J = np.zeros((6, m.nv))
    site = m.site("tcp").id
    mujoco.mj_jacSite(m, d, J[:3], J[3:], site)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    return {"q": q, "qd": qd, "M": M[:7, :7], "bias": d.qfrc_bias[:7], "J": J[:, :7], "tcp": np.r_[d.site_xpos[site], quat]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "crates/hw-arm/tests/data/reference.json")
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/panda/panda.xml"))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(a.seed)
    rows = [json.dumps({k: [float(f"{x:.14g}") for x in v.ravel()] for k, v in sample(m, d, rng).items()}) for _ in range(a.n)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text('{"samples": [\n' + ",\n".join(rows) + "\n]}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
