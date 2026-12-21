"""The ball tracker (position and speed inputs): firmware maths equal the simulator's, and it measures real motion."""
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import biped_env as E
import common as K
import export as X
from balltrack import BallTrack

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware" / "gazemate_walker"
INO = (FW / "gazemate_walker.ino").read_text(encoding="utf8")
TV = math.tan(math.radians(41) / 2)

CPP = r'''#include <cstdio>
#include "balltrack.h"
int main() { BallTrack b; int w, v; float u, s, h, sp, o[4];
  while (scanf("%d %f %d %f %f %f", &w, &u, &v, &s, &h, &sp) == 6) { b.step(u, v, s, h, sp, w, o); printf("%.6f %.6f %.6f %.6f\n", o[0], o[1], o[2], o[3]); } }'''


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
@pytest.mark.parametrize("wide", [0, 1])
def test_firmware_tracker_matches_sim(tmp_path, wide):
    (tmp_path / "t.cpp").write_text(CPP)
    exe = tmp_path / "t.exe"
    subprocess.run(["g++", "-O1", f"-I{FW}", str(tmp_path / "t.cpp"), "-o", str(exe)], check=True)
    rng, rows, seen = np.random.default_rng(1), [], True
    for k in range(600):                                 # a wandering ball that is lost and found again
        if rng.random() < 0.05:
            seen = not seen
        rows.append((wide, 0.8 * math.sin(k / 30) + rng.normal(0, 0.02), int(seen), 0.12 + 0.05 * math.cos(k / 40), math.sin(k / 50) * 3, rng.uniform(0, 1)))
    rows = [(w, round(u, 6), v, round(s, 6), round(h, 6), round(sp, 6)) for w, u, v, s, h, sp in rows]
    out = subprocess.run([str(exe)], input="\n".join(" ".join(map(str, r)) for r in rows), capture_output=True, text=True, check=True)
    got = np.array([[float(v) for v in ln.split()] for ln in out.stdout.splitlines()])
    t = BallTrack()
    want = np.array([t.step(u * E.WIDE_H if wide else math.atan(u * math.tan(E.CAM_HFOV / 2)), v, s, h, sp, E.WIDE_V if wide else TV) for _, u, v, s, h, sp in rows])
    assert np.abs(want).max() > 0.5 and (want == 0).all(1).any()
    assert np.abs(got - want).max() < 2e-3


def test_tracker_measures_the_rolling_ball():
    """In the simulator, with camera and size noise: the reported velocity is close to the ball's true velocity."""
    err = []
    for seed in range(4):
        env = K.make_env("dodge8", lens="wide", ball_track=True)
        o, info = env.reset(seed=seed)
        i = o.size - 22 - 4
        for _ in range(200):
            o, _, term, trunc, info = env.step(np.zeros(4, np.float32))
            v = np.array(info["ball_vel"])
            if np.any(o[i:i + 4]) and np.linalg.norm(v) > 0 and env.blob_mem[1][2] == 0 and len(env.track.pts) >= 9:
                c, s = math.cos(info["yaw"]), math.sin(info["yaw"])
                err.append(np.linalg.norm(o[i + 2:i + 4] * 0.1 - [c * v[0] + s * v[1], -s * v[0] + c * v[1]]))
            if term or trunc:
                break
    assert len(err) > 40 and np.median(err) < 0.04       # the ball rolls at 0.06-0.10 m/s


@pytest.mark.parametrize("sid", ["dock8", "dodge8", "follow8", "line"])
def test_inputs_added_only_on_request(sid):
    a, b = K.make_env(sid, ball_track=False), K.make_env(sid, ball_track=True)
    oa, ob = a.reset(seed=2)[0], b.reset(seed=2)[0]
    assert ob.size == oa.size + 4 == b.observation_space.shape[0]
    fn = INO.split("int buildObs(", 1)[1].split("bool brainReady(", 1)[0]
    assert fn.index("if (withCamEdge)") < fn.index("if (withBall)") < fn.index("(i == shown)")   # before the task inputs


def test_brain_file_records_the_tracker(tmp_path):
    q = X.read_brain(ROOT / "docs" / "brains" / "taskbc8w_beam.gmb")
    assert not q["ball"]
    X.write_brain(q, tmp_path / "b.gmb", name="b", arena8=True, wide=True, ball=True)
    assert X.read_brain(tmp_path / "b.gmb")["ball"] and "bt = brain.flags & 32" in INO
