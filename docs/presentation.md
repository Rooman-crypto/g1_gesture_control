# Presentation guide

For the person running the demo. The robot stands with our own trained policy
(it moves the legs and the waist) and copies the operator's arms from a camera.

## Stop

**Press SELECT on the remote.** All joints go soft and the rope catches the robot.

Other ways to do the same: **Stop** in the launcher (2 clicks), **DAMPING MODE**
on the dashboard (2 clicks), or Ctrl+C in the player's terminal.

Don't close the player's terminal window to stop it: that skips the soft stop.

## Rules

- **The rope stays on the whole time.** The policy can fall.
- One person holds the remote, thumb on SELECT, and watches only the robot.
- Another person stands in front of the camera. A third one on the rope helps.
- Nobody else within reach of the arms, the legs or the rope.
- **Don't press X while the robot carries its own weight.** X stops the
  balancing: the legs only hold a pose and the robot tips over. Lift it with
  the rope first.

## Before the audience comes

- [ ] Robot battery and remote charged
- [ ] Gantry and rope checked, floor clear and flat
- [ ] Network cable from the computer to the robot
- [ ] Camera sees the operator from the hips up, arms stretched out too, and
      nobody else is in the picture
- [ ] In the launcher: preset **Teleoperation**, the right network interface and
      policy file, **Keep-out zone** ticked
- [ ] One full run, exactly like the real one

## Start

1. Lift the robot so that its feet are **off the ground**. Switch it on and
   wait until it has started.
2. Open the launcher (`python launcher.py`), choose the preset
   **Teleoperation** and press **Start robot**.
3. In the player's terminal, type `hanging` and press Enter. Read the
   checklist, then type `policy` and press Enter.
4. The legs move to the standing pose (4 s). Wait for "legs ready" in the terminal.
5. Press **Open dashboard**. Check the battery, the temperatures and the tilt.
6. Lower the robot until both feet are flat on the floor and the rope is just slack.
7. Press **START** on the remote. The policy balances now; a small step at the
   start is normal. Watch it stand for about 10 s before going on.
8. Press **Start camera**. The operator stands with both arms down.
9. First time with this operator or camera position: click the camera's terminal,
   type **c**, press Enter and copy the 3 poses it asks for (also on the dashboard).
10. Press **A** on the remote. The robot copies the operator's arms.

## During the demo

| Button on the remote | What it does                                          |
| -------------------- | ----------------------------------------------------- |
| **SELECT**           | stop: everything soft                                 |
| A                    | arms follow the operator                              |
| B                    | arms go back to rest                                  |
| START                | start balancing                                       |
| X                    | stop balancing - **only when the rope holds the robot** |

- Move calmly. Avoid sudden swings and holding both arms far out for long.
- Show only moves that were rehearsed.
- Press B for breaks and while you talk: the arms cool down.
- To turn the robot, use the turn slider on the dashboard, slowly.

## End

1. Press **B** and wait until the arms are at rest.
2. Tighten the rope until it carries the robot.
3. Press **SELECT**.
4. Close the camera: type **q** in its terminal and press Enter.

## If something goes wrong

| What you see                          | What to do                                                                 |
| ------------------------------------- | -------------------------------------------------------------------------- |
| It shakes, keeps stepping or leans    | SELECT                                                                     |
| It went soft by itself                | A safety limit stopped it; the terminal says which. Lift it, then start again from step 1 |
| It drifts away from its place         | B. If the rope starts to pull: SELECT, lift it and start again             |
| The arms don't follow                 | Press A. Check on the dashboard that the camera sees the operator's arms    |
| One arm goes back to rest             | The camera lost it. Bring the whole arm into the picture                   |
| An arm stops near the body            | The keep-out zone holds it. Move your arm away from your body              |
| An arm went soft ("stuck")            | Move your arm to where the robot's arm is, or press "Stiffen again" on the dashboard |
| "too hot"                             | The arms rest until they have cooled down. Take a break                    |
| Battery warning                       | 25 %: finish soon. 15 %: end now and charge                                |
| The player or the computer crashed    | SELECT needs the player, so it won't work. Take the weight with the rope, then switch the robot off |

Plan B: a video of a good run, or the same demo in the simulator (preset
**Simulation**). Have one of them ready.
