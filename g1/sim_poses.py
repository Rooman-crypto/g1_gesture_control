"""The arms' rest pose, for the sim and hanging mode: where they go at the
start and when teleop stops.

The 14 angles are in SDK motor order (motors 15..28), left arm then right arm:
    shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll, wrist pitch, wrist yaw
Joint directions on the G1 (radians):
    shoulder pitch  negative = arm swings forward / up, positive = backwards
    shoulder roll   left arm: + = out to the side.  right arm: - = out to the side
    elbow           0 = bent 90 degrees, +1.57 = straight, negative = bent more
"""

REST_LEFT = [0.25, 0.2, 0.0, 1.1, 0.0, 0.0, 0.0]    # hanging relaxed by the side
REST_RIGHT = [0.25, -0.2, 0.0, 1.1, 0.0, 0.0, 0.0]  # the same, mirrored
REST_POSE = REST_LEFT + REST_RIGHT
