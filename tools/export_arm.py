"""assets/panda/panda.xml -> assets/panda/arm.json"""

import json
from pathlib import Path

import mujoco
import numpy as np

PANDA = Path(__file__).parents[1] / "assets" / "panda"
HOME = [0.0, -0.311015, 0.0, -2.347423, 0.0, 2.036408, 0.785398]  # tool down at (0.45, 0, 0.35)
QD_MAX = [2.175] * 4 + [2.61] * 3
QDD_MAX = [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]
PALM = {"link": 6, "a": [0.0, -0.06, 0.02], "b": [0.0, 0.06, 0.02], "r": 0.046}  # in the hand frame


def rot(quat):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, quat)
    return m.reshape(3, 3)


def packed(inertia):
    return [inertia[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]


def lump(m, d, bodies, base):
    """Mass, centre and inertia of rigidly joined bodies in the frame of `base`."""
    R, p = d.xmat[base].reshape(3, 3), d.xpos[base]
    mass = m.body_mass[bodies].sum()
    com = [R.T @ (d.xipos[b] - p) for b in bodies]
    c = sum(m.body_mass[b] * x for b, x in zip(bodies, com)) / mass
    total = np.zeros((3, 3))
    for b, x in zip(bodies, com):
        Ri = R.T @ d.ximat[b].reshape(3, 3)
        r = x - c
        total += Ri @ np.diag(m.body_inertia[b]) @ Ri.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return {"mass": mass, "com": c, "inertia": packed(total)}


def main():
    m = mujoco.MjModel.from_xml_path(str(PANDA / "panda.xml"))
    d = mujoco.MjData(m)
    d.qpos[7:9] = 0.02
    mujoco.mj_forward(m, d)
    links = []
    for j in range(7):
        b = m.jnt_bodyid[j]
        Ri = rot(m.body_iquat[b])
        links.append(
            {
                "parent_p": m.body_pos[b],
                "parent_q": m.body_quat[b],
                "axis": m.jnt_axis[j],
                "mass": m.body_mass[b],
                "com": m.body_ipos[b],
                "inertia": packed(Ri @ np.diag(m.body_inertia[b]) @ Ri.T),
                "armature": m.dof_armature[j],
                "damping": m.dof_damping[j],
                "q_min": m.jnt_range[j, 0],
                "q_max": m.jnt_range[j, 1],
                "qd_max": QD_MAX[j],
                "qdd_max": QDD_MAX[j],
                "tau_max": m.actuator_ctrlrange[j, 1],
            }
        )
    b7 = m.jnt_bodyid[6]
    R7, p7 = d.xmat[b7].reshape(3, 3), d.xpos[b7]

    def site(name):
        s = d.site(name)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R7.T @ s.xmat.reshape(3, 3)).ravel())
        return {"p": R7.T @ (s.xpos - p7), "q": q}

    capsules = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            z = rot(m.geom_quat[g])[:, 2] * m.geom_size[g, 1]
            link = m.body_jntadr[m.geom_bodyid[g]]
            capsules.append({"link": link, "a": m.geom_pos[g] - z, "b": m.geom_pos[g] + z, "r": m.geom_size[g, 0]})
    hand = d.body("hand")
    to7 = [R7.T @ (hand.xpos + hand.xmat.reshape(3, 3) @ np.array(PALM[k]) - p7) for k in "ab"]
    capsules.append({**PALM, "a": to7[0], "b": to7[1]})

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [clean(v) for v in x]
        return int(x) if isinstance(x, (int, np.integer)) else round(float(x), 14) + 0.0

    out = clean(
        {
            "links": links,
            "hand": lump(m, d, [m.body(n).id for n in ("hand", "left_finger", "right_finger")], b7),
            "tcp": site("tcp"),
            "ft": site("ft"),
            "capsules": capsules,
            "home": HOME,
        }
    )
    rows = []
    for k, v in out.items():
        if isinstance(v, list) and isinstance(v[0], dict):
            body = ",\n    ".join(json.dumps(x) for x in v)
            rows.append(f'  "{k}": [\n    {body}\n  ]')
        else:
            rows.append(f'  "{k}": {json.dumps(v)}')
    (PANDA / "arm.json").write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
