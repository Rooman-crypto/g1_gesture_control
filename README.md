# g1_gesture_control

Show an arm gesture to the webcam, the Unitree G1 does it.

- `body_gestures.py` – webcam + MediaPipe, recognises the gesture
- `g1_player.py` – makes the G1 do it (sim or real robot, needs `unitree_sdk2py`)
- `teleop.py` – turns your arm keypoints into G1 joint angles (for `--teleop`)

## Setup (once, on Linux)

```
python3 -m venv .venv
.venv/bin/pip install mediapipe opencv-python
```

## Run

Terminal 1 – the player (start first):

```
python3 g1_player.py                    # sim (unitree_mujoco running, elastic band on)
python3 g1_player.py --robot enp2s0     # real robot, your network interface
```

Terminal 2 – the camera:

```
.venv/bin/python body_gestures.py --sim
```

Teleoperation (sim only) – the robot copies your arms:

```
python3 g1_player.py --teleop                        # player
python body_gestures.py --teleop --sim-host <VM IP>  # camera; add --mirror to mirror you
```

Press `c` in teleop mode to calibrate it (3 poses: arms down, arms forward, goalpost;
`c` again cancels, `x` deletes the calibration).
Arm speed: `g1_player.py --teleop --speed 0.8` (rad/s, default 1.2).

In the camera window: `c` calibrate, `f` fullscreen, `q` quit.
Pose model: `--model lite` (fastest), `full` (default) or `heavy` (most accurate, slowest);
downloaded into `models/` the first time.
In the player terminal you can also type a gesture (`list` shows them all).
