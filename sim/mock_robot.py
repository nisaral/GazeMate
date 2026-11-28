"""Fake GazeMate robot: serves the SAME HTTP API as the ESP32-CAM firmware, backed by MuJoCo.

  http://localhost:8080/                  phone-style control page
  http://localhost:8080/servo?pan=&tilt=  set angles in degrees (0-180, 90 = centre)
  http://localhost:8080/state             JSON angles
  http://localhost:8080/capture           JPEG frame from the robot's camera
  http://localhost:8081/stream            MJPEG stream

Point the ROS 2 bridge or any client at it instead of the real robot:
  python sim/mock_robot.py
  ros2 launch gazemate_bridge gazemate.launch.py robot_ip:=127.0.0.1  (ports: see --ctrl-port/--stream-port)
Includes simulated Wi-Fi latency and servo speed limits from GazeMateEnv.
"""
import argparse
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gazemate_env import GazeMateEnv  # noqa: E402

PAGE = (Path(__file__).resolve().parents[1] / "firmware/gazemate_esp32cam/gazemate_esp32cam.ino")


def load_index_html():
    src = PAGE.read_text(encoding="utf-8")
    html = src.split('R"HTML(', 1)[1].split(')HTML"', 1)[0]
    return html.replace("':81/stream'", "':' + (Number(location.port) + 1) + '/stream'")


class SimRobot:
    """Runs the physics in a background thread at the control rate."""

    def __init__(self, latency_s=0.12, hz=15, target_rgba=None):
        self.target_rgba = target_rgba
        self.lock = threading.Lock()
        self.target_deg = [90, 90]
        self.pending = []                     # (apply_time, pan, tilt): Wi-Fi latency
        self.latency, self.dt = latency_s, 1.0 / hz
        self.jpeg = b""
        self.reset_req = None
        self.ready = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()
        self.ready.wait()

    def _make_env(self):
        # The OpenGL context is bound to the thread that creates it, so build the env here.
        self.env = GazeMateEnv(render_mode="rgb_array", latency_steps=(0, 0))
        self.env.reset(seed=0)
        self.env.difficulty = 1.0
        if self.target_rgba:
            gid = self.env.model.body('target').geomadr[0]
            self.env.model.geom_rgba[gid] = self.target_rgba

    def reset(self, seed):
        """Request a new episode (new target placement); applied by the physics thread."""
        done = threading.Event()
        with self.lock:
            self.reset_req = (seed, done)
        done.wait(2.0)

    def command(self, pan, tilt):
        with self.lock:
            self.pending.append((time.time() + self.latency, pan, tilt))

    laser_cmd_t = 0.0
    laser_req = False

    def set_laser(self, on):
        """Mirror of the firmware: 2 s dead-man timeout and a tilt interlock (tilt <= 90)."""
        self.laser_req, self.laser_cmd_t = bool(on), time.time()

    def laser_on(self, tilt):
        return self.laser_req and time.time() - self.laser_cmd_t < 2.0 and tilt <= 90

    def state(self):
        q = self.env.data.qpos
        tilt = int(round(90 + math.degrees(q[1])))
        return {"pan": int(round(90 + math.degrees(q[0]))), "tilt": tilt,
                "laser": int(self.laser_on(tilt)), "ms": int(time.time() * 1000)}

    def _loop(self):
        self._make_env()
        env = self.env
        while True:
            t0 = time.time()
            with self.lock:
                req, self.reset_req = self.reset_req, None
                if req:
                    env.reset(seed=req[0])
                    self.pending = []
                    self.target_deg = [int(round(90 + math.degrees(x))) for x in env.data.ctrl]
                    req[1].set()
                due = [p for p in self.pending if p[0] <= t0]
                self.pending = [p for p in self.pending if p[0] > t0]
            if due:
                self.target_deg = list(due[-1][1:])
            want = np.radians(np.array(self.target_deg, float) - 90)
            lo, hi = env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1]
            step = np.clip(want - env.data.ctrl, -env.max_step, env.max_step)  # servo speed
            env.data.ctrl[:] = np.clip(env.data.ctrl + step, lo, hi)
            env._move_target()
            for _ in range(env.substeps):
                mujoco.mj_step(env.model, env.data)
            frame = env.render()[:, :, ::-1]
            self.jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            self.ready.set()
            time.sleep(max(0.0, self.dt - (time.time() - t0)))


def make_handler(robot, index_html):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(index_html.encode(), "text/html")
            elif u.path == "/servo":
                q = parse_qs(u.query)
                st = robot.state()
                pan = int(np.clip(int(q.get("pan", [st["pan"]])[0]), 0, 180))
                tilt = int(np.clip(int(q.get("tilt", [st["tilt"]])[0]), 30, 150))
                robot.command(pan, tilt)
                if "laser" in q:
                    robot.set_laser(q["laser"][0] == "1")
                self._send(json.dumps(robot.state()).encode(), "application/json")
            elif u.path == "/reset":   # mock only (not on the real firmware)
                robot.reset(int(parse_qs(u.query).get("seed", [0])[0]))
                self._send(json.dumps(robot.state()).encode(), "application/json")
            elif u.path == "/state":
                self._send(json.dumps(robot.state()).encode(), "application/json")
            elif u.path == "/capture":
                self._send(robot.jpeg, "image/jpeg")
            elif u.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=gazemateframe")
                self.end_headers()
                try:
                    while True:
                        j = robot.jpeg
                        self.wfile.write(b"\r\n--gazemateframe\r\nContent-Type: image/jpeg\r\n"
                                         + f"Content-Length: {len(j)}\r\n\r\n".encode() + j)
                        time.sleep(robot.dt)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-port", type=int, default=8080)
    ap.add_argument("--stream-port", type=int, default=8081)
    ap.add_argument("--latency", type=float, default=0.12, help="simulated Wi-Fi latency (s)")
    ap.add_argument("--target-color", default="red", help="red|orange|yellow|green|blue|purple")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'perception'))
    from colors import SIM_RGBA
    robot = SimRobot(latency_s=args.latency, target_rgba=SIM_RGBA[args.target_color])
    handler = make_handler(robot, load_index_html())
    for port in (args.stream_port,):
        threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever,
                         daemon=True).start()
    print(f"Mock GazeMate on http://localhost:{args.ctrl_port}/  "
          f"stream http://localhost:{args.stream_port}/stream")
    ThreadingHTTPServer(("0.0.0.0", args.ctrl_port), handler).serve_forever()


if __name__ == "__main__":
    main()
