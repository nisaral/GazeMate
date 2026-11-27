"""GazeMate face: animated eyes on any phone/laptop browser (replaces an OLED).

  python face/face_server.py            # open http://<laptop-ip>:8090 on your phone
Controllers POST what the robot perceives:
  POST /update  {"u": 0.3, "v": -0.1, "visible": 1, "mood": "tracking"}
The page polls /state ~20x per second.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("face.html").read_bytes()
STATE = {"u": 0.0, "v": 0.0, "visible": 0, "mood": "idle", "t": time.time()}
LOCK = threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/state"):
            with LOCK:
                s = dict(STATE)
            if time.time() - s["t"] > 2:      # no controller updates -> idle
                s["mood"] = "idle"
            self._send(json.dumps(s).encode(), "application/json")
        else:
            self._send(PAGE, "text/html")

    def do_POST(self):
        if self.path.startswith("/update"):
            n = int(self.headers.get("Content-Length", 0))
            try:
                upd = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                upd = {}
            with LOCK:
                STATE.update({k: upd[k] for k in ("u", "v", "visible", "mood") if k in upd})
                STATE["t"] = time.time()
            self._send(b"{}", "application/json")
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    print(f"GazeMate face on http://0.0.0.0:{args.port}/  (open from your phone on the same Wi-Fi)")
    ThreadingHTTPServer(("0.0.0.0", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
