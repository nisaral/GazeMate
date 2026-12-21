"""The 160 deg lens: the firmware maths (lens.h) equals the simulator's, and the two lenses never mix."""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import biped_env as E
import common as K
import export as X

ROOT = Path(__file__).resolve().parents[1]
FW = ROOT / "firmware" / "gazemate_walker"

CPP = r'''#include <cstdio>
#include "lens.h"
int main() { int w; float a, b; while (scanf("%d %f %f", &w, &a, &b) == 3) printf("%.7f %.7f\n", lensU(a, b, w), lensMemU(a, b, w)); }'''


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
def test_firmware_lens_matches_sim(tmp_path):
    (tmp_path / "t.cpp").write_text(CPP)
    exe = tmp_path / "t.exe"
    subprocess.run(["g++", "-O1", f"-I{FW}", str(tmp_path / "t.cpp"), "-o", str(exe)], check=True)
    rng = np.random.default_rng(0)
    rows = [(w, *rng.uniform(-1, 1, 2)) for w in (0, 1) for _ in range(300)]
    out = subprocess.run([str(exe)], input="\n".join(f"{w} {a:.7f} {b:.7f}" for w, a, b in rows), capture_output=True, text=True, check=True)
    got = np.array([[float(v) for v in ln.split()] for ln in out.stdout.splitlines()])
    want = np.array([(E.wide_u(a * E.WIDE_H, b * E.WIDE_V) if w else a, E.mem_u(a, b, bool(w))) for w, a, b in rows])
    assert np.abs(got - want).max() < 2e-4


def test_wide_u_is_the_true_floor_bearing():
    """Project a floor point through the tilted fisheye and back: u must give its compass bearing."""
    c, s = np.cos(E.CAM_TILT), np.sin(E.CAM_TILT)
    for r, az in [(0.1, 0.5), (0.3, 0.9), (0.5, -0.7), (0.08, 0.0)]:
        f, right, up = r * np.cos(az), r * np.sin(az), -0.126
        v = np.array([right, up * c + f * s, -(f * c - up * s)])
        x, y = E.wide_project(v)
        assert E.wide_u(float(x), float(y)) * E.WIDE_H == pytest.approx(az, abs=1e-6)


def test_wide_lens_sees_the_side():
    seen = {}
    for lens in ("normal", "wide"):
        env = K.make_env("follow8", lens=lens)
        o, _ = env.reset(seed=3)
        n = []
        for _ in range(150):
            o, _, term, trunc, _ = env.step(np.zeros(4, np.float32))
            assert env.observation_space.shape == o.shape and np.all(np.isfinite(o))
            n.append(o[-12])
            if term or trunc:
                break
        seen[lens] = np.mean(n)
    assert seen["wide"] >= seen["normal"]


def test_brain_file_records_the_lens(tmp_path):
    q = X.read_brain(ROOT / "docs" / "brains" / "taskbc8_beam.gmb")
    assert not q["wide"]
    X.write_brain(q, tmp_path / "w.gmb", name="w", arena8=True, wide=True)
    assert X.read_brain(tmp_path / "w.gmb")["wide"]
    ino = (FW / "gazemate_walker.ino").read_text(encoding="utf8")
    assert "(bool)(b.flags & 16) == cam.wide" in ino and "if (!lensOk(brain)) return false;" in ino
