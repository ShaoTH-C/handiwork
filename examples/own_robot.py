"""Your robot instead of ours: a class with `read` and `write`, and one insertion with it.

Copy this file and replace the three bodies. The ones here lead a peg through MuJoCo on a body that floats, the way one leads
an arm with torque control.
"""

import mujoco
import numpy as np

import handiwork as hw

TOOL = """
  <worldbody>
    <body name="tool" pos="0.55 -0.03 0.15" quat="0 1 0 0" gravcomp="1">
      <freejoint name="arm"/>
      <inertial pos="0 0 0" mass="2.5" diaginertia="0.02 0.02 0.02"/>
      <body name="fingers">
        <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-9 1e-9 1e-9"/>
        <site name="sensor"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld name="grip" body1="fingers" body2="part_peg" relpose="0 0 0.045 0 1 0 0" solref="0.002 1"/>
  </equality>
  <sensor>
    <force site="sensor"/>
    <torque site="sensor"/>
  </sensor>
</mujoco>"""


class MyRobot:
    period = 0.002  # s between two commands
    wrist = None  # lowest and highest angle of the last joint, only a nut needs it

    def __init__(self, scene):
        """Connect, close the fingers on the peg. The skill takes the offset of the sensor out by itself."""
        self.m = mujoco.MjModel.from_xml_string(scene.xml.replace("</mujoco>", TOOL))
        self.d = mujoco.MjData(self.m)
        self.steps = round(self.period / self.m.opt.timestep)
        self.sensor = hw.Wrist(mass=0, com=[0, 0, 0], period=self.period)
        self.law = hw.Impedance(self.period)
        self.state = None

    def read(self):
        """Wait for the next period, then say where the tool is and what it feels.

        Franka: pose=state.O_T_EE, wrench=-K_F_ext_hat_K, twist=J @ state.dq, q=state.q
        UR: pose=getActualTCPPose(), twist=getActualTCPSpeed(), q=getActualQ(); getActualTCPForce() has the axes of the
        base, turn it into those of the tool
        ROS: a quaternion in a message has w last, here it is first
        """
        mujoco.mj_step(self.m, self.d, self.steps)
        tool, v = self.d.body("tool"), self.d.joint("arm").qvel
        pose = np.concatenate([tool.xpos, tool.xquat])
        twist = np.concatenate([v[:3], tool.xmat.reshape(3, 3) @ v[3:]])
        self.state = hw.State(pose=pose, wrench=self.sensor.wrench(-self.d.sensordata, pose, twist), twist=twist)
        return self.state

    def write(self, command):
        """Pass it on and return.

        Torques: tau = J.T @ law.wrench(state, command, inertia), plus Coriolis and what holds the arm up
        Poses: law = hw.Admittance(period) once in __init__, then law.pose(state, command) is where to go next, for servoL
        Gripper: command.grip is the width to go to, command.grip_force the most it may press; command.holding says whether
        the weight of the part is on the arm
        """
        self.d.body("tool").xfrc_applied = self.law.wrench(self.state, command, [2.5, 2.5, 2.5, 0.02, 0.02, 0.02])
        self.d.eq_active[self.m.eq("grip").id] = command.holding
        self.sensor.carry(0.095 if command.holding else 0, com=[0, 0, 0.015])


hole = {"name": "hole", "kind": "hole", "at": [0, 0], "radius": 8e-3, "clearance": 5e-5, "depth": 0.025}
part = {"name": "peg", "kind": "peg", "radius": 8e-3, "length": 0.06, "pose": [0.55, -0.03, 0.105, 1, 0, 0, 0]}
robot = MyRobot(hw.build({"board": {"pose": [0.52, 0, 0, 1, 0, 0, 0]}, "fixtures": [hole], "parts": [part]}))

done = hw.insert(
    robot,
    hw.Peg(radius=8e-3),
    hw.Hole(radius=8.05e-3, depth=0.025),
    at=[0.523, -0.004, 0.038],  # where the camera says the hole is; it is at 0.52, 0
    error=5e-3,
    tip=0.045,  # from the point between the fingers to the end of the peg
)
print(done)
