# g1_gesture_control

Show an arm gesture to the webcam and the Unitree G1 does it, or let the G1 copy your arms (teleop).

- `camera.py` runs on the computer with the webcam (Windows is fine).
- `player.py` runs on Linux with `unitree_sdk2py`. It controls the sim or the real robot.

## Setup

On the camera computer:

```bash
python -m venv .venv311
.venv311\Scripts\pip install -r requirements.txt     # Linux: .venv311/bin/pip
```

On the player computer, only `unitree_sdk2py` is needed.

## Run

Start the player first. In the sim, start unitree_mujoco and turn on the elastic band.

```bash
python3 player.py                  # sim: gestures, and teleop when the camera sends arm angles
python3 player.py --robot enp2s0   # real robot, through your network interface
```

Then start the camera with the venv's Python (`.venv311\Scripts\python`). Give the player computer's IP the first time; it is remembered in `settings.json`.

```bash
python camera.py --host 192.168.1.50   # first time
python camera.py                       # gestures
python camera.py teleop                # the robot copies your arms (sim only)
```

Keys in the camera window:

| Key | Action |
|-----|--------|
| `c` | Calibrate. In teleop, press `c` again to cancel. |
| `x` | Teleop only: delete the calibration. |
| `f` | Fullscreen. |
| `q` | Quit. |

In the player terminal you can type a gesture name or id (`list` shows them all).

More options:

- Camera: `--model lite` (faster) or `--model heavy` (more accurate), `--camera 1` (another webcam), `--mirror` (teleop: the robot mirrors you).
- Player: `--speed 0.8` (teleop arm speed in rad/s, default 1.2), `--all` (real robot: all 16 actions).

## Calibration

| Mode | Poses | Saved in |
|------|-------|----------|
| Gestures | Arms down, arms straight up, arms out to the sides | `calibration.json` |
| Teleop | Arms down, arms straight forward, goalpost (upper arms out to the sides, forearms up) | `teleop_calibration.json` |

## The 16 gestures

"Left" and "right" are your own sides. For one-arm gestures, keep the other arm down. Hold still gestures for about half a second.

| Id | Gesture | Show the camera | The robot in the sim |
|---:|---------|-----------------|----------------------|
| 0 | release arm | both arms down | arms down at rest |
| 1 | shake hand | one arm pointing forward at the camera, chest height, still | right hand forward, shaking |
| 2 | high five | one hand beside your face, still | right hand up beside the head |
| 3 | hug | both arms open wide at chest height | both arms forward and wide |
| 4 | high wave | one hand above your head, waving | right hand high, waving |
| 5 | clap | clap a few times in front of your chest | claps three times |
| 6 | face wave | one hand at face height, waving | right hand waving in front of the face |
| 7 | left kiss | left hand to your mouth | left hand to the mouth, then forward |
| 8 | heart | both arms over your head, hands touching | big heart over the head |
| 9 | right heart | both hands together in front of your chest | hands together in front of the right chest |
| 10 | hands up | both hands above your head, apart | both arms up in a V |
| 11 | x-ray | forearms crossed in front of your chest | forearms crossed in front of the chest |
| 12 | right hand up | right hand above your head, still | right arm up |
| 13 | reject | one hand in front of your chest, wagging side to side | right hand wagging in front of the chest |
| 14 | right kiss | right hand to your mouth | right hand to the mouth, then forward |
| 15 | two-hand kiss | both hands to your mouth | both hands to the mouth, then forward |

The sim moves are my own versions. On the real robot, `player.py --robot` plays Unitree's premade actions, which look different. By default only ids 0, 2, 3, 4, 10 and 12 are enabled; `--all` enables all 16.

## Files

| Path | What it is |
|------|------------|
| `g1/detector.py` | Gesture rules, from camera keypoints to a gesture. |
| `g1/calibration.py` | Gesture calibration. |
| `g1/teleop.py` | Your arm angles, turned into G1 joint angles. |
| `g1/teleop_calibration.py` | Teleop calibration. |
| `g1/vision.py` | Webcam, MediaPipe models (downloaded into `models/`) and drawing. |
| `g1/sim_poses.py` | Keyframes of the 16 sim gestures. |
| `g1/sim_player.py` | Sim control: low-level `rt/lowcmd`, never sent to the real robot. |
| `g1/teleop_follower.py` | Sim teleop: follows your arms, speed-limited. |
| `g1/robot_player.py` | Real robot, using `G1ArmActionClient`. |
| `g1/inputs.py`, `g1/gestures.py`, `g1/settings.py` | UDP and terminal input, gesture names, remembered settings. |
