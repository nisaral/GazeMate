"""System identification for the real (or mock) GazeMate. Run this on hardware day.

Measures:
  1. HTTP round-trip time of /servo                       (command latency, part of Wi-Fi delay)
  2. Camera latency: time from a servo step until the image changes
  3. Servo speed: degrees/second, from the video (image shift) and from step size / settle time
  4. Achievable control rate (frames/s from /capture)

Writes sim2real/robot_params.json, which GazeMateEnv can load (GazeMateEnv.from_params) so the
simulator matches the real robot's delays and speed before retraining / fine-tuning.

Usage:
  python sim2real/calibrate.py --robot http://192.168.1.50      # real robot (port 80)
  python sim2real/calibrate.py --robot http://127.0.0.1:8080    # mock robot sanity check
Keep the scene static (no moving people) and textured (not a blank wall) while it runs.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests

OUT = Path(__file__).with_name("robot_params.json")


def grab(s, robot):
    t = time.time()
    jpg = s.get(f"{robot}/capture", timeout=3).content
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    return img.astype(np.float32), t


def image_shift(a, b):
    """Horizontal pixel shift between two frames via phase correlation."""
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    return dx, dy


def settle(s, robot, pan, tilt, wait=1.5):
    s.get(f"{robot}/servo", params={"pan": pan, "tilt": tilt}, timeout=3)
    time.sleep(wait)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="http://127.0.0.1:8080")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--step-deg", type=int, default=30)
    args = ap.parse_args()
    s, R = requests.Session(), args.robot

    # 1. command round trip
    rtts = []
    for _ in range(20):
        t = time.time()
        s.get(f"{R}/state", timeout=3)
        rtts.append(time.time() - t)
    rtt = float(np.median(rtts))

    # 4. capture rate
    t = time.time()
    for _ in range(15):
        grab(s, R)
    fps = 15 / (time.time() - t)

    # 2 + 3. step responses
    cam_lat, move_time, deg_per_px = [], [], []
    for k in range(args.trials):
        start = 90 - args.step_deg // 2 if k % 2 == 0 else 90 + args.step_deg // 2
        end = 180 - start
        settle(s, R, start, 90)
        ref, _ = grab(s, R)
        t_cmd = time.time()
        s.get(f"{R}/servo", params={"pan": end, "tilt": 90}, timeout=3)
        # Sum small frame-to-frame shifts: phase correlation fails for one big ref->final jump.
        first_move, last_move, prev, total_dx = None, None, ref, 0.0
        while time.time() - t_cmd < 2.0:
            img, t_img = grab(s, R)
            dx, _ = image_shift(prev, img)
            if abs(dx) > 1.0:
                first_move = first_move or t_img - t_cmd
                last_move = t_img - t_cmd
                total_dx += dx
            prev = img
        if first_move is not None:
            cam_lat.append(first_move)
            move_time.append(max(last_move - first_move, 1e-3))
            if abs(total_dx) > 5:
                deg_per_px.append(abs(end - start) / abs(total_dx))
        print(f"trial {k}: step {start}->{end} deg, first motion seen {first_move}, "
              f"image shift {total_dx:.1f}px", flush=True)

    settle(s, R, 90, 90, 0.5)
    params = {
        "http_rtt_s": rtt,
        "capture_fps": fps,
        "camera_latency_s": float(np.median(cam_lat)) if cam_lat else None,
        "servo_speed_deg_s": float(args.step_deg / np.median(move_time)) if move_time else None,
        "deg_per_pixel": float(np.median(deg_per_px)) if deg_per_px else None,
    }
    if params["deg_per_pixel"]:
        # horizontal FOV estimate (image width 320 at QVGA; adjust if you change frame size)
        params["est_hfov_deg"] = params["deg_per_pixel"] * prev.shape[1]
    OUT.write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
