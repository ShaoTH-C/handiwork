"""An arm out of MuJoCo Menagerie that takes joint torques. It has no sensor in the wrist and feels with its motors.

git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
python examples/menagerie_arm.py mujoco_menagerie/kuka_iiwa_14/iiwa14.xml
"""

import sys

import mujoco
import numpy as np

import handiwork as hw

FLANGE, REST = "attachment_site", [0, 0.7, 0, -1.6, 0, 0.84, 0]
TIP = 0.05  # from the flange to the end of the peg


class Arm:
    period = 1e-3
    wrist = None

    def __init__(self, path, scene):
        world = mujoco.MjSpec.from_string(scene.xml)
        world.attach(mujoco.MjSpec.from_file(path), prefix="arm_", frame=world.worldbody.add_frame())
        flange, peg = world.site("arm_" + FLANGE), world.body("part_peg")
        peg.add_site(name="held", pos=[0, 0, TIP], quat=[0, 1, 0, 0])
        # MuJoCo's own weld is soft, 5 N across the peg turn it by 50 degrees
        grip = world.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_SITE, solref=[1e-3, 1])
        grip.name1, grip.name2 = flange.name, "held"
        world.add_exclude(bodyname1=flange.parent.name, bodyname2=peg.name)
        self.m = m = world.compile()
        self.d = d = mujoco.MjData(m)
        m.actuator_gainprm[:] = m.actuator_biasprm[:] = 0
        n = len(REST)
        self.v, self.site = slice(m.nv - n, m.nv), m.site(flange.name).id
        d.qpos[-n:] = REST
        mujoco.mj_kinematics(m, d)
        d.joint("part_peg_j").qpos[:3] = d.site(self.site).xpos - [0, 0, TIP]
        mujoco.mju_mat2Quat(d.joint("part_peg_j").qpos[3:], (self.tool()[:3, :3] @ np.diag([1, -1, -1])).ravel())
        mujoco.mj_forward(m, d)
        self.jac, self.mass, self.tau = np.zeros((6, m.nv)), np.zeros((m.nv, m.nv)), np.zeros(n)
        self.law, self.observer = hw.Impedance(self.period), hw.Observer(n, period=self.period)

    def tool(self):
        t, at = np.eye(4), self.d.site(self.site)
        t[:3, :3], t[:3, 3] = at.xmat.reshape(3, 3), at.xpos
        return t

    def read(self):
        m, d, v, t = self.m, self.d, self.v, self.tool()
        mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], self.site)
        mujoco.mj_fullM(m, d, self.mass)
        self.J, M, self.up = self.jac[:, v], self.mass[v, v], d.qfrc_bias[v] - d.qfrc_passive[v]
        self.A = np.linalg.solve(M, self.J.T)
        self.observer.step(M, self.up, d.qvel[v], self.tau)
        felt = self.observer.wrench(np.vstack([t[:3, :3].T @ self.J[:3], t[:3, :3].T @ self.J[3:]]))
        self.state = hw.State(pose=t, wrench=felt, twist=self.J @ d.qvel[v])
        return self.state

    def write(self, command):
        inertia = np.linalg.inv(self.J @ self.A)
        # in the null space: calms the elbow, and the hand does not feel it
        calm = -2 * self.d.qvel[self.v]
        push = self.law.wrench(self.state, command, inertia) - inertia @ (self.A.T @ calm)
        self.tau = self.J.T @ push + calm + self.up
        self.d.qfrc_applied[self.v] = self.tau
        self.d.eq_active[0] = command.holding
        mujoco.mj_step(self.m, self.d, round(self.period / self.m.opt.timestep))


scene = {
    "board": {"pose": [0.55, 0.05, 0, 1, 0, 0, 0]},
    "fixtures": [{"name": "hole", "kind": "hole", "at": [0, 0], "radius": 8e-3, "clearance": 1e-4, "depth": 0.025}],
    "parts": [{"name": "peg", "kind": "peg", "radius": 8e-3, "length": 0.06, "pose": [0.55, 0.3, 0, 1, 0, 0, 0]}],
}
done = hw.insert(
    Arm(sys.argv[1], hw.build(scene)),
    hw.Peg(radius=8e-3),
    hw.Hole(radius=8.1e-3, depth=0.025),
    at=[0.553, 0.048, 0.038],  # the hole is at 0.55, 0.05
    error=5e-3,
    tip=TIP,
    grip_sigma=(1e-4, 1e-4),  # no fingers between which the peg could have slipped
)
print(done)
