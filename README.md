# g1_gesture_control

Webcam teleoperation and gestures for the Unitree G1.

- [Operating guide](docs/operating.md): start, control and stop the robot, step by step
- [Gestures and hand signs](docs/gestures.md)

## Install

```bash
# camera computer
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip

# player computer (Linux): needs unitree_sdk2py
pip install onnxruntime numpy                 # only for --policy
```

## Launcher

```bash
python launcher.py                 # starts the player and the camera, with presets
                                   #   (Ubuntu: sudo apt install python3-tk)
```

## Player

```bash
python3 player.py                  # finds the sim or the real robot by itself
python3 player.py --sim            # the sim (start unitree_mujoco first)
python3 player.py --robot eth0     # the real robot, standing with Unitree's controller
python3 player.py --robot eth0 --hanging
                                   # the real robot hanging, feet off the ground
python3 player.py --robot eth0 --hanging --policy policies/policy.onnx
                                   # a trained policy balances it, ONLY on the gantry
                                   #   (works with --sim too)
# more options
#   --speed RAD_S                  fastest arm joint speed
#   --imu-pitch DEG                trims the policy's lean
#   --no-keepout                   the arms may hit the robot's own body
#   --hand                         the robot's hands go where yours are (less tested)
#   --help                         all of them, safety limits too
```

The player prints a dashboard link (port 8080): open it in any browser. Every
run is logged to `logs/`.

| Remote (hanging) | What it does                                            |
| ---------------- | ------------------------------------------------------- |
| SELECT           | stop: damping mode, all joints soft                     |
| A / B            | teleop on / off (off at the start with a policy)        |
| START            | start the policy                                        |
| X                | stop the policy: nothing balances the robot after this  |

## Camera

```bash
python camera.py teleop            # the robot copies your arms
python camera.py                   # show a gesture, the robot does it (standing robot)
python hands.py                    # hand signs instead
#   --mirror                       the robot is your mirror image
#   --no-window                    without a screen, e.g. over ssh: keys in the terminal
#                                  (the launcher's default)
#   --details                      fps, angles and other numbers on the picture
#   --host 10.0.0.5                only if the player isn't found by itself
```

Keys in the camera window: `c` calibrate, `x` delete the teleop calibration,
`f` fullscreen, `q` quit.
