"""The trained balance policy: it moves the legs and the waist so the robot
stands (and turns on the spot) while teleop moves the arms. SIM ONLY for now.

The policy is a policy.onnx exported by unitree_rl_mjlab (task
Unitree-G1-Teleop-Flat). Everything it needs to know about the robot (gains,
default pose, action scale, joint order) is read from the file itself.
It runs 50 times a second and needs onnxruntime and numpy
(pip install onnxruntime numpy), imported only when a policy is used.

What the policy sees each step (92 numbers, in this order, like in training):
  base_ang_vel      3   pelvis gyro, rad/s
  projected_gravity 3   gravity's direction in the pelvis frame
  command           3   turn command: vx, vy (always 0 here), wz rad/s
  arm_command       8   teleop arm targets minus the default pose
                        (L pitch, roll, yaw, elbow, R pitch, roll, yaw, elbow)
  phase             2   sin/cos of the step clock, 0 while standing
  joint_pos        29   joint angles minus the default pose
  joint_vel        29   joint speeds
  actions          15   its own last output
Its output: 15 numbers; leg and waist target = default + scale * output."""

import math

NUM_MOTORS = 29
NUM_ACTIONS = 15          # legs (12) and waist (3): motors 0..14
POLICY_DT = 0.02          # s: the policy runs 50 times a second, like in training
PHASE_PERIOD = 0.6        # s: the step clock's period (training)
STAND_BELOW = 0.1         # command size at or below which the phase is 0 (standing)
TURN_MAX = 0.6            # rad/s: the turn speeds the policy was trained for
ARM_COMMAND_IDS = (15, 16, 17, 18, 22, 23, 24, 25)  # shoulder pitch/roll/yaw, elbow per arm
FALLEN_TILT = 45.0        # degrees: tilted more than this = fallen, the policy stops


def projected_gravity(quat):
    """Gravity's direction (0, 0, -1 in the world) seen from the body.
    quat: the body's orientation (w, x, y, z), as the IMU sends it."""
    w, x, y, z = quat
    # The world z axis in body coordinates is the last row of the rotation
    # matrix; gravity points the other way.
    return [-2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y))]


def imu_correction(pitch_deg):
    """The rotation that undoes an IMU reading `pitch_deg` (degrees, + = forward,
    like the robot's rpy) when the robot is really upright, as a quaternion
    (w, x, y, z). Use with `correct_imu`."""
    a = math.radians(-pitch_deg) / 2
    return (math.cos(a), 0.0, math.sin(a), 0.0)


def correct_imu(quat, gyro, fix):
    """The IMU's orientation and gyro with its mounting / calibration error `fix`
    (from imu_correction) taken out: orientation = quat * fix, and the gyro turned
    into the corrected body frame."""
    w1, x1, y1, z1 = quat
    w2, x2, y2, z2 = fix
    q = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
         w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
         w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    # gyro in the corrected frame: rotate it by the inverse of fix (a turn about y)
    c = w2 * w2 - y2 * y2   # cos of the angle
    s = 2 * w2 * y2         # sin of the angle
    gx, gy, gz = gyro
    return list(q), [c * gx - s * gz, gy, s * gx + c * gz]


def tilt_degrees(gravity):
    """How far the body leans from upright, in degrees."""
    gz = max(-1.0, min(1.0, -gravity[2] / max(1e-9, math.sqrt(sum(g * g for g in gravity)))))
    return math.degrees(math.acos(gz))


def phase(t, turn):
    """The step clock the policy was trained with: (sin, cos) of where we are in
    a 0.6 s period, or (0, 0) when the command is so small it means standing."""
    if abs(turn) <= STAND_BELOW:
        return [0.0, 0.0]
    p = (t % PHASE_PERIOD) / PHASE_PERIOD
    return [math.sin(2 * math.pi * p), math.cos(2 * math.pi * p)]


def observation(gyro, quat, turn, arm_targets, q, dq, default, last_action, t):
    """The 92 numbers the policy sees, in training's order.
    arm_targets: the 29 motor targets the arms are sent (only the arm command
    joints are used); q, dq: the measured joint angles and speeds."""
    obs = list(gyro)
    obs += projected_gravity(quat)
    obs += [0.0, 0.0, turn]
    obs += [arm_targets[i] - default[i] for i in ARM_COMMAND_IDS]
    obs += phase(t, turn)
    obs += [a - b for a, b in zip(q, default)]
    obs += list(dq)
    obs += list(last_action)
    return obs


def _floats(text):
    return [float(v) for v in text.split(",")]


class Policy:
    """Loads policy.onnx and turns the robot's state into leg and waist targets."""

    def __init__(self, path):
        import numpy as np  # only needed with a policy
        import onnxruntime as ort
        self.np = np
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.joint_names = meta["joint_names"].split(",")
        self.kp = _floats(meta["joint_stiffness"])
        self.kd = _floats(meta["joint_damping"])
        self.default = _floats(meta["default_joint_pos"])
        self.scale = _floats(meta["action_scale"])
        self.input = self.session.get_inputs()[0].name
        size = self.session.get_inputs()[0].shape[-1]
        if len(self.default) != NUM_MOTORS or len(self.scale) != NUM_ACTIONS or size != 92:
            raise ValueError(f"{path}: not a G1 teleop policy (29 joints, 15 actions, 92 inputs)")
        if not self.joint_names[0].startswith("left_hip_pitch") or "waist_pitch" not in self.joint_names[14]:
            raise ValueError(f"{path}: unexpected joint order {self.joint_names[:15]}")
        self.reset()

    def reset(self):
        """Start again: no last action, the step clock at 0."""
        self.last_action = [0.0] * NUM_ACTIONS
        self.t = 0.0

    def step(self, gyro, quat, turn, arm_targets, q, dq):
        """One policy step (call it every POLICY_DT): the 15 leg and waist targets."""
        obs = observation(gyro, quat, turn, arm_targets, q, dq, self.default, self.last_action, self.t)
        x = self.np.asarray([obs], dtype=self.np.float32)
        action = self.session.run(None, {self.input: x})[0][0]
        self.last_action = [float(a) for a in action]
        self.t += POLICY_DT
        return [d + s * a for d, s, a in zip(self.default, self.scale, self.last_action)]
