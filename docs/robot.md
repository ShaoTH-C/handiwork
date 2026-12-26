# Your own robot

`insert`, `mesh` and `thread` talk to a robot through two calls. [own_robot.py](../examples/own_robot.py) is a complete one in less than 90 lines, a peg on a body that floats in MuJoCo; copy it and replace the three bodies.

```python
import handiwork as hw


class MyArm:
    period = 0.002  # s, whole milliseconds, 1 to 10
    wrist = (-2.8, 2.8)  # limits of the last joint, None without

    def read(self):
        """Wait for the next period and return what the robot senses."""
        return hw.State(pose=..., wrench=..., twist=..., opening=..., q=...)

    def write(self, command):
        """Follow this until the next one comes."""


done = hw.insert(MyArm(), hw.Peg(radius=8e-3), hw.Hole(radius=8.1e-3, depth=25e-3), at=[0.52, 0.03, 0.12], error=5e-3, tip=0.045)
```

The part is in the hand and the hand somewhere above the mate when the call starts. `at` is where the camera, the drawing or a taught pose says the mate is: the middle of the mouth of the hole, or of the end of the shaft or the bolt, in the base of the robot. `error` is how far off that can be in x and in y, `axial_error` in z. `tip` is how far the end of the part is from the point between the fingers. `done` says whether it worked and why the skill thinks so: depth and force at the stop, where the mate really was, how the part sat in the hand, and every change of phase with its reason.

## What the robot tells

| `State` | | |
|---|---|---|
| `pose` | the tool in the base | the tool is the point between the finger tips, z points out of the hand, y is the way the fingers close |
| `wrench` | what the surroundings do to the tool | about that point, along the axes of the tool, N and Nm, without the weight of hand and part |
| `opening` | m between the fingers | without it a part that slips goes unnoticed, and the hand waits `open_time`, 1 s unless you say so, for the fingers to let go |
| `twist` | velocity of the tool, axes of the base | m/s, then rad/s, `J @ qd`; an arm that takes torques needs it, for the others it is made from the poses |
| `q` | joint positions | only `thread` looks at the last one |

A pose can be x y z and a quaternion with w first, a 4 x 4 matrix, 16 numbers column by column as in libfranka's `O_T_EE`, or x y z and a rotation vector as a UR sends it. ROS messages have w last.

Use the external wrench acting on the tool. In a simulated sign check, a load opposing the positive tool z axis gives a negative `wrench[2]`. The adapter must convert the sensor convention to the tool convention.

`hw.Wrist` makes this wrench out of a raw sensor: it takes away the offset, and the weight and the inertia of hand and part. An offset that stays the same does no harm: a skill reads it in free air above the mate and sends it along as `command.zero`, which both laws below take off. A controller of your own that presses with a measured force has to take it off too. `hw.Observer` makes a wrench out of joint torques, for an arm without a sensor at the wrist. When the sensor is faster than `period`, pass the mean over the period and not the last sample: every new command shakes the hand a little, and a single sample always catches the same moment of it.

## What the robot is told

| arm | in `write` |
|---|---|
| takes torques | `J.T @ law.wrench(state, command, inertia)`, plus gravity and Coriolis torques |
| takes poses | `law.pose(state, command)` |
| has an impedance controller | `command.goal`, `command.stiffness` and `command.press`, seen from `command.frame` |

`law` is a `hw.Impedance(period)` or a `hw.Admittance(period)` that you make once and keep, it remembers the last period. It begins again at the present pose with every skill, that is when `command.first` is true, and when the tool is more than 15 mm or 0.15 rad from where it was. `J` is the Jacobian of the tool along the axes of the base, linear rows first, and the wrench of `hw.Impedance` is along the same axes. `inertia` is what the arm weighs at the tool, `inv(J @ inv(M) @ J.T)`, or the diagonal of that, three masses and three moments of inertia; the damping comes from it. `help(hw.Impedance)`, `help(hw.Admittance)` and `help(hw.Wrist)` say the rest.

An arm with seven joints needs something that holds its elbow, on top of these torques and without a force at the tool: `(I - J.T @ A.T) @ (k * (q0 - q) - d * qd)` with `A = inv(M) @ J.T @ inertia`, the full matrix. An arm that takes poses needs a new one every 2 ms or faster and should be where it was sent within 30 ms: the later it follows, the harder the part lands.

The gripper goes to `command.grip` with at most `command.grip_force`. `command.holding` says whether the part's weight hangs on the arm.

When something breaks, a `read` that raises, a pose that is none, a wrench that is not a number, the last command that `write` gets says stand still, at the last good pose. Then the exception comes up to you.

The skills ask for 2000 N/m in free motion, for 1500 N/m and 100 Nm/rad while they feel for the hole, and for 200 N/m once the part is in. They press with 5 to 13 N. In free motion the hand has to stay within 10 mm and 6 degrees of where it is sent, or the skill gives up with the reason `no_path`.

## Check a simulated adapter

1. Start with `hw.FloatingHand` and the intended part dimensions, period and sensor noise.
2. Supply a known test wrench. A force along positive tool x appears in `wrench[0]`. A force opposing tool z makes `wrench[2]` negative.
3. `hw.check(robot, tip=0.045)` commands motion. In the simulator it moves the hand through three poses, leans by 3° and rotates that lean. Review the residual wrench, delay and twist estimates before simulating contact.
4. Track `done.reason` and the event sequence through an overload and a failed insertion. The overload threshold applies to a filtered signal. Brief contact peaks can exceed that threshold.

These checks exercise the software interface. A hardware integration requires independent safeguards, application-specific limits and validation of the robot and tooling.

## When it stops

`done.reason` is one word, `done.events[-1]["why"]` has the numbers.

| reason | look at |
|---|---|
| `wrench_sign` | the sign of the wrench, or its axes: they are those of the tool, not of the base |
| `no_force` | the hand stands still over the mate and the wrench stays at zero: no wrench, or somebody holds the arm |
| `no_path` | the hand is not where it was sent: gravity torques, a base frame that is turned, joint limits. "something is in the way": the part touches before it should, `tip` is too short or `at` too low |
| `slipped` | the fingers let go of the part, or `opening` is not the width between them |
| `lost` | the mate is farther from `at` than `error`, the hole is smaller than you said, `tip` is wrong, or the zero of the sensor drifts |
| `jammed` | the part does not go down although it stands over the hole: the clearance, a hand that can not turn, or a bevel around the mouth wider than 1 mm that `Hole(chamfer=...)` does not name |
| `empty_grasp` | the fingers are closed further than the part allows when the skill starts: there is nothing between them |
| `overload` | the force went over `max_force`: something hard is in the way, or the hole is not as deep as you said |
| `timeout` | `limit` is over. "no face down to 5.0 mm below the estimate" among the events: `tip` is too long or `at` too high |

In a simulation, give joints without `armature` one, a wrist of 0.002 kg m² is too light for 100 Nm/rad at 2 ms. Hold the part with fingers or with a stiff weld. MuJoCo's own weld gives way by centimetres when 5 N push from the side, `solref="0.001 1"` makes it hold.

## With a loop of your own

`hw.Insert`, `hw.Mesh` and `hw.Thread` are the skills without the loop, for a ROS 2 timer or a controller callback:

```python
task = hw.Insert(peg, hole, at, tip=0.045, period=0.002)


def on_timer():
    command = task.tick(state())
    if task.done:
        print(task.result)
    return command
```

`tick` raises a ValueError when the state is no state. `task.stop()` is the command to stand still that you send then.
