# Gestures

The standing robot plays Unitree's premade actions when `camera.py` or
`hands.py` sees a gesture. The number or the name also works typed in the
player's terminal (`list` shows them).

## Body gestures (`camera.py`)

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
