# Franka Emika Panda

`panda.xml` is derived from `franka_emika_panda/panda.xml` of MuJoCo Menagerie, commit 0b8773ab17a2472e819ac366cd9f73d4df352435, Apache-2.0 (`LICENSE`).

Changes:

- the seven joints are driven by torque motors `act1` .. `act7` (87 N m, 12 N m for the wrist) instead of position servos
- body `ft_link` without joint between `link7` and `hand`, site `ft`, sensors `ft_force` and `ft_torque`
- site `tcp` on the hand, 103.4 mm from the flange, midway between the pads
- the tendon `grip_t` measures the opening in metres; `grip` is a position servo on it, kp 5000 N/m, kv 100 N s/m, 60 N
- no meshes: capsules on the links, boxes for palm, fingers and pads; arm geoms do not collide with each other
- pads 17 x 17 mm, friction 1.0, `condim 6`, `solref 0.001`
- table plane, contact options, markers `<!--HW:...-->` for the scene text
- no keyframe

Inertias, joint limits, armature, damping and the finger equality are the original ones.

`arm.json` is written by `python tools/export_arm.py`: the same model as plain numbers for the controller.
