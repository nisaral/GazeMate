"""Colour-blob target detector: works on sim frames and the real ESP32-CAM.

Returns the same (u, v, visible) the RL env uses, so policies trained in sim can run on real images:
u, v in [-1, 1] with (0, 0) = image centre, u positive = right, v positive = up.

Default: red objects (HSV wraps around 0, so two ranges). Tune with --tune on a live stream.
Usage:
  python perception/color_detector.py --url http://localhost:8081/stream          # mock robot
  python perception/color_detector.py --url http://192.168.1.50:81/stream --tune  # real robot
"""
import argparse

import cv2
import numpy as np

RED = [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))]


class ColorDetector:
    def __init__(self, ranges=RED, min_area_frac=0.0005):
        self.ranges = ranges
        self.min_area_frac = min_area_frac

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = sum(cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in self.ranges)
        return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def __call__(self, bgr):
        """-> (u, v, visible, area_frac)"""
        m = self.mask(bgr)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return 0.0, 0.0, 0.0, 0.0
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        h, w = m.shape
        area = stats[i, cv2.CC_STAT_AREA] / (h * w)
        if area < self.min_area_frac:
            return 0.0, 0.0, 0.0, 0.0
        cx, cy = cents[i]
        return float(2 * cx / w - 1), float(1 - 2 * cy / h), 1.0, float(area)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8081/stream")
    ap.add_argument("--tune", action="store_true", help="show HSV sliders")
    args = ap.parse_args()
    det = ColorDetector()
    cap = cv2.VideoCapture(args.url)
    if args.tune:
        cv2.namedWindow("mask")
        for name, val, mx in [("h_lo", 0, 180), ("h_hi", 10, 180), ("s_lo", 120, 255), ("v_lo", 70, 255)]:
            cv2.createTrackbar(name, "mask", val, mx, lambda _: None)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.tune:
            g = lambda n: cv2.getTrackbarPos(n, "mask")  # noqa: E731
            det.ranges = [((g("h_lo"), g("s_lo"), g("v_lo")), (g("h_hi"), 255, 255))]
            cv2.imshow("mask", det.mask(frame))
        u, v, vis, _ = det(frame)
        if vis:
            h, w = frame.shape[:2]
            cv2.circle(frame, (int((u + 1) * w / 2), int((1 - v) * h / 2)), 8, (0, 255, 0), 2)
        cv2.imshow("GazeMate detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


if __name__ == "__main__":
    main()
