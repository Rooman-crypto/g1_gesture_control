import unittest
from types import SimpleNamespace
from unittest.mock import patch

from g1.detector import Arm, GestureDetector, measure
from g1.hands import classify_single_frame_pose


def hand_landmarks(points):
    return [SimpleNamespace(x=x, y=y) for x, y in points]


def thumb_up_landmarks():
    points = [(0.5, 0.8)] * 21
    points[0] = (0.5, 0.8)
    points[2] = (0.35, 0.7)
    points[3] = (0.31, 0.55)
    points[4] = (0.25, 0.4)
    points[5] = (0.6, 0.6)
    points[6] = (0.65, 0.65)
    points[8] = (0.55, 0.7)
    points[9] = (0.5, 0.5)
    points[10] = (0.55, 0.55)
    points[12] = (0.5, 0.65)
    points[13] = (0.4, 0.55)
    points[14] = (0.45, 0.65)
    points[16] = (0.45, 0.75)
    points[17] = (0.35, 0.6)
    points[18] = (0.4, 0.7)
    points[20] = (0.45, 0.75)
    return hand_landmarks(points)


def peace_sign_landmarks():
    points = [(0.5, 0.8)] * 21
    points[0] = (0.5, 0.8)
    points[2] = (0.4, 0.65)
    points[3] = (0.43, 0.66)
    points[4] = (0.48, 0.6)
    points[5] = (0.55, 0.6)
    points[6] = (0.56, 0.46)
    points[8] = (0.56, 0.3)
    points[9] = (0.5, 0.5)
    points[10] = (0.5, 0.4)
    points[12] = (0.5, 0.27)
    points[13] = (0.45, 0.55)
    points[14] = (0.44, 0.62)
    points[16] = (0.44, 0.7)
    points[17] = (0.4, 0.6)
    points[18] = (0.4, 0.7)
    points[20] = (0.45, 0.75)
    return hand_landmarks(points)


def arm(band="DOWN", across=-0.5, forward=False):
    result = Arm()
    result.visible = True
    result.band = band
    result.across = across
    result.forward = forward
    return result


def body_frame(right=None, left=None):
    return {
        "R": right or arm(),
        "L": left or arm(),
        "nose_up": 0.0,
        "hands_dist": 1.0,
        "crossed": False,
    }


class GestureMappingTests(unittest.TestCase):
    def test_detects_new_finger_signs(self):
        self.assertEqual(classify_single_frame_pose(thumb_up_landmarks()), "thumbs_up")
        self.assertEqual(classify_single_frame_pose(peace_sign_landmarks()), "peace_sign")

    def test_only_right_arm_waving_above_head_triggers_high_wave(self):
        detector = GestureDetector()
        with patch.object(detector, "waving", return_value=True), \
                patch.object(detector, "holding_still", return_value=False):
            self.assertEqual(detector.classify(body_frame(right=arm("HIGH"))), "high wave")
            self.assertEqual(detector.classify(body_frame(left=arm("HIGH"))), "none")

    def test_shake_hand_requires_right_arm_forward(self):
        detector = GestureDetector()
        with patch.object(detector, "waving", return_value=False), \
                patch.object(detector, "holding_still", return_value=True):
            right_forward = body_frame(right=arm("CHEST", forward=True))
            left_forward = body_frame(left=arm("CHEST", forward=True))
            self.assertEqual(detector.classify(right_forward), "shake hand")
            self.assertEqual(detector.classify(left_forward), "none")

    def test_right_heart_is_right_hand_on_chest(self):
        detector = GestureDetector()
        f = body_frame(right=arm("CHEST", across=0.0))
        self.assertEqual(detector.classify(f), "right heart")

    def test_chest_wag_remains_reject_instead_of_right_heart(self):
        detector = GestureDetector()
        f = body_frame(right=arm("CHEST", across=0.0))
        with patch.object(detector, "waving", return_value=True):
            self.assertEqual(detector.classify(f), "reject")

    def test_hand_at_the_mouth_is_a_kiss(self):
        detector = GestureDetector()
        at_mouth = lambda: SimpleNamespace(**{**vars(arm("FACE")), "mouth": 0.2})
        self.assertEqual(detector.classify(body_frame(right=at_mouth())), "right kiss")
        self.assertEqual(detector.classify(body_frame(left=at_mouth())), "left kiss")
        self.assertEqual(detector.classify(body_frame(right=at_mouth(), left=at_mouth())), "two-hand kiss")

    def test_hands_opening_and_closing_is_a_clap(self):
        detector = GestureDetector()
        raw = None
        for k in range(30):  # 1 s at 30 fps, the hands closing and opening 3 times
            f = body_frame(right=arm("CHEST", across=-0.3), left=arm("CHEST", across=0.3))
            f["hands_dist"] = 0.2 + 0.6 * abs(((k / 5) % 2) - 1)
            _, raw = detector.update(f, k / 30)
        self.assertEqual(raw, "clap")

    def test_hands_held_apart_is_not_a_clap(self):
        detector = GestureDetector()
        for k in range(30):
            f = body_frame(right=arm("CHEST", across=-0.3), left=arm("CHEST", across=0.3))
            f["hands_dist"] = 0.8
            _, raw = detector.update(f, k / 30)
        self.assertNotEqual(raw, "clap")

    def test_measure_with_a_person_in_view(self):
        # A whole body, so measure() runs all of its code (not just the early "no person" return).
        lm = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.99) for _ in range(33)]
        lm[11].x, lm[12].x = 0.62, 0.38             # shoulders 150 px apart
        lm[13].y = lm[14].y = 0.65                  # elbows
        for i in range(15, 23):                     # wrists and fingers: arms down
            lm[i].y = 0.8
        f = measure(lm, lm, 640, 480)
        self.assertIsNotNone(f)
        self.assertEqual(GestureDetector().classify(f), "none")


if __name__ == "__main__":
    unittest.main()
