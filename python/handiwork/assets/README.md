# Franka Hand and Panda

From `franka_emika_panda` of MuJoCo Menagerie, commit 0b8773ab17a2472e819ac366cd9f73d4df352435, Apache-2.0. Changed files:

`hand.xml`, the hand alone:

- it hangs on a body `flange` of 2.5 kg that floats, with site `ft` and sensors `ft_force` and `ft_torque` between the two
- site `tcp` on the hand, 103.4 mm from the flange, midway between the pads
- the fingers are driven by a position servo on the tendon between them, 60 N
- no meshes: boxes for palm, fingers and pads, a cylinder for the flange
- pads 17 x 17 mm, friction 1.0, `condim 6`, `solref 0.001`
- table plane, contact options, markers `<!--HW:...-->` for the scene text

The arm of `hw.Bench`, `hw.PANDA_XML`, is a changed `panda.xml`. What is different stands in `assets/panda/README.md` of the source.
