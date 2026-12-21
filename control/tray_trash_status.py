"""Debounce the visible tray's trash status using distinct head-camera captures."""
import cv2
import numpy as np


class TrayTrashStatus:
    def __init__(self):
        self.status = "미확인"
        self.clear_since = None
        self.previous_capture = None
        self.initial_hull = None
        self.parked_pixels = {}

    def observe(self, rgb, hull, trash_box, captured, positions):
        last = self.previous_capture
        if captured == last:
            return self.status
        if last is not None and not 0 < captured - last <= 0.5:
            self.clear_since = None
        self.previous_capture = captured
        first = self.initial_hull is None
        if first:
            self.initial_hull = hull.copy()
        if first or not trash_box[2]:
            purple = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV),
                                 (126, 72, 45), (175, 255, 255))
            red, green, blue = cv2.split(rgb.astype(np.int16))
            purple[(red - green < 17) | (blue - green < 20)] = 0
            # Parked grippers protrude at the bottom edges even with an empty tray.
            # Ignore their starting silhouette only while that arm is folded.
            for side, edge in (("left", slice(0, 155)), ("right", slice(480, 640))):
                if (positions[side + "_arm_shoulder_lift.pos"] < -85
                        and positions[side + "_arm_elbow_flex.pos"] > 85):
                    patch = purple[310:, edge]
                    if first:
                        self.parked_pixels[side] = cv2.dilate(patch, np.ones((13, 13), np.uint8))
                    if side in self.parked_pixels:
                        patch[self.parked_pixels[side] > 0] = 0
        if trash_box[2] and trash_box[3]:
            status = "검출"
        else:
            # Include the starting footprint: the dark-tray hull can shrink under the arm.
            tray = np.zeros(rgb.shape[:2], dtype=np.uint8)
            for footprint in (self.initial_hull, hull):
                cv2.fillConvexPoly(tray, footprint, 255)
            covered = cv2.countNonZero(cv2.bitwise_and(purple, tray))
            if covered > 0.01 * cv2.countNonZero(tray):
                status = "집게 가림 추정"
            else:
                if self.clear_since is None:
                    self.clear_since = captured
                status = "없음 확인 (2초)" if captured - self.clear_since >= 2 else "없음 확인 중"
        if status in ("검출", "집게 가림 추정"):
            self.clear_since = None
        self.status = status
        return status
