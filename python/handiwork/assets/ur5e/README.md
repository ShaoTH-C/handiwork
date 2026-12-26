# UR5e with Robotiq 2F-85

`ur5e.xml` is derived from `universal_robots_ur5e/ur5e.xml` (BSD-3-Clause, `LICENSE.ur5e`) and `robotiq_2f85/2f85.xml` (BSD-2-Clause, `LICENSE.2f85`) of MuJoCo Menagerie, commit 0b8773ab17a2472e819ac366cd9f73d4df352435.

Changes:

- the gripper is mounted on the flange, body `flange` without joint, site `ft`, sensors `ft_force` and `ft_torque`
- site `tcp` between the pads, 8.5 mm above their lower end
- no meshes: the arm shows its collision capsules, the gripper got capsules and boxes; arm geoms do not collide with each other
- the masses that came from meshes, gripper mount and silicone pads, are written down as numbers
- Euler integration at 0.5 ms: with `implicitfast` the servos' damping of 400 Nms/rad moves the bodies differently from what the force sensor is computed from
- the pads' `solref` is `0.001 4` instead of `0.004 1`, the same stiffness with four times the damping: MuJoCo's friction has no spring, so every knock on the part leaves a bit of slide
- the motor of the fingers may give 27 instead of 5, that is the 235 N per pad of the data sheet
- table plane, contact options, markers `<!--HW:...-->` for the scene text
- no keyframe

Everything else, joints, inertias, servos, friction of the pads and the linkage of the gripper, is the original.
