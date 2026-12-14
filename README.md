# g1_gesture_control

Webcam gestures and teleoperation for the Unitree G1.

```bash
# camera computer
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip

# player computer: needs unitree_sdk2py
python3 player.py                  # finds the sim or the real robot by itself
python3 player.py --sim            # or say which
python3 player.py --robot eth0
python3 player.py --robot eth0 --hanging   # robot hanging, teleop only
                                   # stop: SELECT on the remote, Ctrl+C or the dashboard -> damping mode
# the player prints a dashboard link (port 8080): open it in any browser
# every run is logged to logs/ (--no-log: don't)
python3 plot_log.py                # graphs of the newest log (needs matplotlib)

# camera
python camera.py                   # show a gesture, the robot does it
python camera.py teleop            # the robot copies your arms
python camera.py --host 10.0.0.5   # only if the player isn't found by itself
python hands.py                    # hand signs instead (list in g1/hands.py)
```

Keys in the camera window: `c` calibrate, `x` delete the teleop calibration, `f` fullscreen, `q` quit.

| Id  | Gesture       | Show the camera                                    |
| --: | ------------- | -------------------------------------------------- |
|   0 | release arm   | both arms down                                     |
|   1 | shake hand    | one arm forward at chest height, still             |
|   2 | high five     | one hand beside your face, still                   |
|   3 | hug           | both arms open wide at chest height                |
|   4 | high wave     | one hand above your head, waving                   |
|   5 | clap          | clap a few times in front of your chest            |
|   6 | face wave     | one hand at face height, waving                    |
|   7 | left kiss     | left hand to your mouth                            |
|   8 | heart         | both arms over your head, hands touching           |
|   9 | right heart   | both hands together in front of your chest         |
|  10 | hands up      | both hands above your head, apart                  |
|  11 | x-ray         | forearms crossed in front of your chest            |
|  12 | right hand up | right hand above your head, still                  |
|  13 | reject        | one hand in front of your chest, wagging           |
|  14 | right kiss    | right hand to your mouth                           |
|  15 | two-hand kiss | both hands to your mouth                           |
