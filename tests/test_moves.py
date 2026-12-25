"""Scripted moves and turn-by-angle: the firmware (moves.h) does exactly what the simulator reference (moves.py) does."""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import moves as M
from biped_env import tuned_gait
from gait import GAIT_DEFAULTS

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware" / "gazemate_walker"
H = (FW / "moves.h").read_text(encoding="utf8")
INO = (FW / "gazemate_walker.ino").read_text(encoding="utf8")
PAGE = (FW / "page.h").read_text(encoding="utf8")


def params(knees=False):
    p = dict(GAIT_DEFAULTS)
    p.update(tuned_gait())
    p.update(hip_sign=(1.0, -1.0), ankle_sign=(-1.0, 1.0), hip_off=(0.03, -0.02), ankle_off=(0.01, 0.0), knees=knees)
    return p


def test_table_matches_reference():
    rows = re.findall(r"\{([\d.]+)f, \{([^}]*)\}\}", H)
    want = [(d, k) for n in M.MOVE_NAMES for d, k in M.MOVES[n]]
    assert len(rows) == len(want)
    for (d, k), (wd, wk) in zip(rows, want):
        assert float(d) == pytest.approx(wd) and [float(x.rstrip("f")) for x in k.split(",")] == pytest.approx(list(wk))
    assert re.findall(r'"(\w+)"', re.search(r"MOVE_NAMES\[\] = \{([^}]*)\}", H).group(1)) == M.MOVE_NAMES


def test_moves_end_standing_and_stay_gentle():
    p = params()
    for n in M.MOVE_NAMES:
        mp = M.MovePlayer(p)
        assert mp.start(n, [0.4, -0.4, 0.2, 0.2])            # starts mid-stride: blends from there
        out = []
        while (q := mp.step(0.02)) is not None:
            out.append(q)
        out = np.array(out)
        assert len(out) * 0.02 == pytest.approx(sum(d for d, _ in M.MOVES[n]), abs=0.05)
        assert np.abs(np.diff(out, axis=0)).max() < 0.08, n    # no jumps: under 4 rad/s
        assert out[-1] == pytest.approx(mp._servo(M.Z), abs=0.02)
        assert np.abs(out[:, 2:]).max() <= M.A + 0.25           # within ankle lean (+ start pose)


def test_move_aborts_on_fall():
    mp = M.MovePlayer(params())
    mp.start("wave", [0, 0, 0, 0])
    assert mp.step(0.02) is not None
    assert mp.step(0.02, roll=1.0) is None and mp.aborted


def lagged_robot(t, h, steps=2000):
    """A crude robot whose turn rate follows the command with a 0.3 s lag, so it coasts after w goes to 0."""
    rate, ws = 0.0, []
    for _ in range(steps):
        if not t.on:
            break
        w = t.step(0.02, h)
        ws.append(w)
        rate += (1.8 * w - rate) * 0.02 / 0.3
        h += rate * 0.02
    for _ in range(100):                                   # let it coast to a stop
        rate += -rate * 0.02 / 0.3
        h += rate * 0.02
    return h, ws


def test_turner_turns_the_right_way_and_stops():
    for angle in (np.pi / 2, -np.pi / 2, np.pi):
        t = M.Turner()
        t.start(angle, 0.3)
        h, ws = lagged_robot(t, 0.3)
        assert not t.on and abs(h - (0.3 + angle)) < 0.1, angle
        assert ws[0] * angle > 0
    t = M.Turner()
    t.start(-1.0, 0.0)
    assert t.step(0.02, 0.0) < 0


def test_world_yaw_rate():
    assert M.yaw_rate([0, 0, 1.0], 0, 0) == pytest.approx(1.0)
    assert M.yaw_rate([0, 0.5, 0.5], np.pi / 2, 0) == pytest.approx(0.5)       # rolled 90 deg: body y is world up


CPP = r'''#include <cstdio>
#include "moves.h"
int main(int argc, char** argv) {
  GaitParams p; p.hip_sign[0] = 1; p.hip_sign[1] = -1; p.ankle_sign[0] = -1; p.ankle_sign[1] = 1;
  p.hip_off[0] = 0.03f; p.hip_off[1] = -0.02f; p.ankle_off[0] = 0.01f; p.ankle_off[1] = 0; p.knees = argc > 2;
  p.knee_crouch = KC; p.fall_rad = FR;
  MovePlayer m; float q0[6] = {0.4f, -0.4f, 0.2f, 0.2f, 0.1f, 0.1f}, q[6];
  m.start(p, argv[1], q0);
  for (int t = 0; t < 400; t++) { float roll = (t == 150 && argv[1][0] == 'd') ? 1.0f : 0.0f;
    if (!m.step(p, 0.02f, roll, 0, q)) { printf("end %d\n", m.aborted); break; }
    for (int j = 0; j < m.nj; j++) printf("%.6f ", q[j]); printf("\n"); }
  Turner tr; tr.start(1.2f, 0.1f); float h = 0.1f, rate = 0;
  while (tr.on) { float w = tr.step(0.02f, h); printf("w %.6f\n", w); rate += (1.8f * w - rate) * 0.02f / 0.3f; h += rate * 0.02f; }
  float g[3] = {0.1f, 0.4f, 0.7f}; printf("y %.6f\n", worldYawRate(g, 0.3f, -0.2f)); }'''


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
@pytest.mark.parametrize("knees", [False, True])
@pytest.mark.parametrize("name", M.MOVE_NAMES)
def test_firmware_matches_reference(tmp_path, name, knees):
    p = params(knees)
    (tmp_path / "t.cpp").write_text(CPP.replace("KC", f"{p['knee_crouch']}f").replace("FR", f"{p['fall_rad']}f"))
    exe = tmp_path / "t.exe"
    subprocess.run(["g++", "-O1", f"-I{FW}", str(tmp_path / "t.cpp"), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe), name] + (["k"] if knees else []), capture_output=True, text=True, check=True).stdout.split("\n")
    mp = M.MovePlayer(p)
    mp.start(name, [0.4, -0.4, 0.2, 0.2, 0.1, 0.1])
    rows = [r for r in out if r and r[0] not in "ewy"]
    for t, r in enumerate(rows):
        q = mp.step(0.02, roll=1.0 if (t == 150 and name[0] == "d") else 0.0)
        assert q is not None and [float(x) for x in r.split()] == pytest.approx(q, abs=1e-4), (name, t)
    assert mp.step(0.02, roll=1.0 if (len(rows) == 150 and name[0] == "d") else 0.0) is None
    assert out[len(rows)] == f"end {int(mp.aborted)}"
    tr = M.Turner()
    tr.start(1.2, 0.1)
    _, ws = lagged_robot(tr, 0.1)
    assert [float(r.split()[1]) for r in out if r.startswith("w ")] == pytest.approx(ws, abs=1e-4)
    assert float([r for r in out if r.startswith("y ")][0].split()[1]) == pytest.approx(M.yaw_rate([0.1, 0.4, 0.7], 0.3, -0.2), abs=1e-5)


def test_firmware_and_page_offer_every_move():
    assert '#include "moves.h"' in INO and 'c == "move"' in INO and 'c == "turn"' in INO
    for n in M.MOVE_NAMES:
        assert f"mv('{n}')" in PAGE, n
