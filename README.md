# g1_gesture_control

Webcam gestures and teleoperation for the Unitree G1.

```bash
# camera computer
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip

# player computer: needs unitree_sdk2py
python3 player.py                  # finds the sim or the real robot by itself
python3 player.py --sim            # or say which (sim: teleop only)
python3 player.py --robot eth0
python3 player.py --robot eth0 --hanging   # robot hanging (feet off the ground), teleop only
python3 player.py --sim --hand     # teleop in hand mode: the robot's hands go where yours are
                                   #   (newer, less tested - try it in the sim first)
python3 player.py --sim --policy policy.onnx
                                   # a trained policy balances the legs and the waist
                                   #   while teleop moves the arms; turn on the spot
                                   #   with the dashboard's turn slider
                                   #   (needs: pip install onnxruntime numpy)
python3 player.py --sim --no-keepout
                                   # no keep-out zone: nothing stops the arms from hitting
                                   #   the robot's own body (works in every mode)
python3 player.py --robot eth0 --hanging --policy policy.onnx
                                   # the same on the real robot, ONLY on the gantry:
                                   #   START on the remote starts it, X stops it; a joint
                                   #   too fast, a tilt over 20 degrees or lost robot
                                   #   state switches it to damping mode
                                   # remote in hanging mode: A = teleop on, B = teleop off
                                   #   (with --policy teleop starts off)
                                   # --imu-pitch DEG: the IMU reads DEG (+ = forward)
                                   #   when the robot is upright; the policy gets it corrected
                                   # stop: SELECT on the remote, Ctrl+C or the dashboard -> damping mode
# the player prints a dashboard link (port 8080): open it in any browser
#   (graphs, a robot figure, logs with zoom, events and notes, loop health,
#    gestures, and remote teleop: move the arms with sliders)
# every run is logged to logs/ (--no-log: don't)
python3 plot_log.py                # graphs of the newest log (needs matplotlib)

# camera
python camera.py                   # show a gesture, the robot does it (standing robot)
python camera.py teleop            # the robot copies your arms' shape
                                   #   (hand mode if the player was started with --hand)
python camera.py --host 10.0.0.5   # only if the player isn't found by itself
python camera.py --no-video        # don't show the camera window on the dashboard
python hands.py                    # hand signs instead (table below)
```

Keys in the camera window: `c` calibrate, `x` delete the teleop calibration,
`f` fullscreen, `q` quit.

| Id  | Gesture       | Show the camera                                    |
| --: | ------------- | -------------------------------------------------- |
|   0 | release arm   | both arms down                                     |
|   1 | shake hand    | right arm forward at chest height, still           |
|   2 | high five     | one hand beside your face, still                   |
|   3 | hug           | both arms open wide at chest height                |
|   4 | high wave     | wave your right hand above your head               |
|   5 | clap          | clap your hands in front of you                    |
|   6 | face wave     | one hand at face height, waving                    |
|   7 | left kiss     | left hand at your mouth                            |
|   8 | heart         | both arms over your head, hands touching           |
|   9 | right heart   | right hand on your chest                           |
|  10 | hands up      | both hands above your head, apart                  |
|  11 | x-ray         | forearms crossed in front of your chest            |
|  12 | right hand up | right hand above your head, still                  |
|  13 | reject        | one hand in front of your chest, wagging           |
|  14 | right kiss    | right hand at your mouth                           |
|  15 | two-hand kiss | both hands at your mouth                           |

## Hand signs (`hands.py`)

`hands.py` looks only at your hands. Hold a sign still for 0.3 s; one hand
then waits 2 s before its next sign. Signs of both hands within 0.85 s of
each other count as one two-hand sign.

| Sign        | Make it                            | Right hand    | Left hand   | Both hands    |
| ----------- | ---------------------------------- | ------------- | ----------- | ------------- |
| open palm   | all five fingers open              | high five     | shake hand  | hug           |
| wave        | open palm, swaying left and right  | high wave     | face wave   | clap          |
| point up    | only the index finger up           | right hand up | hands up    | hands up      |
| thumbs up   | thumb up, the other fingers curled | high wave     | high wave   | high wave     |
| peace       | index and middle fingers up        | right kiss    | left kiss   | two-hand kiss |
| pinch heart | thumb and index tips touching      | right heart   | heart       | heart         |
| shaka       | thumb and little finger out        | right kiss    | left kiss   | two-hand kiss |
| fist        | all fingers curled                 | reject        | release arm | release arm   |
| horns       | index and little finger out        | x-ray         | x-ray       | x-ray         |

Two different signs at once:

| Signs                                       | Gesture       |
| ------------------------------------------- | ------------- |
| wave + open palm (either hand)              | clap          |
| left point up + right open palm             | high five     |
| open palm + pinch heart (either hand)       | hug           |
| shaka + pinch heart (either hand)           | two-hand kiss |
| fist + open palm (either hand)              | release arm   |
