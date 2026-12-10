"""Every published brain file loads and runs, and the firmware agrees with the simulator on what the brain sees."""
import re
from pathlib import Path

import numpy as np
import pytest

import export as X
from biped_env import ARENA, BLOB_MEM_S, BLOBS

ROOT = Path(__file__).resolve().parents[1]
BRAINS = sorted((ROOT / "docs" / "brains").glob("*.gmb"))
INO = (ROOT / "firmware" / "gazemate_walker" / "gazemate_walker.ino").read_text(encoding="utf8")


@pytest.mark.parametrize("path", BRAINS, ids=lambda p: p.name)
def test_brain_loads_and_runs(path):
    q = X.read_brain(path)
    nin = len(q["mean"])
    out = X.Int8Actor(q)(np.zeros(nin, np.float32))
    assert out.ndim == 1 and np.all(np.isfinite(out))


def test_firmware_blob_slots_match_sim():
    ids = {"pad": 0, "box0": 1, "ball": 2, "line": 3, None: -1}
    m = re.search(r"const int SLOT\[8\]\[2\] = \{(.*?)\};", INO)
    assert m, "SLOT table not found in the firmware"
    pairs = [tuple(int(v) for v in p.split(",")) for p in re.findall(r"\{\s*(-?\d+\s*,\s*-?\d+)\s*\}", m.group(1))]
    assert pairs == [tuple(ids[n] for n in BLOBS[t]) for t in ARENA]


def test_firmware_blob_memory_matches_sim():
    m = re.search(r"const float BLOB_MEM_S = ([\d.]+)f;", INO)
    assert m and float(m.group(1)) == BLOB_MEM_S
    assert "memU(" in INO, "firmware must dead-reckon the blob memory like mem_u() in biped_env.py"
