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


def test_refit_output_reduces_rounding_error():
    rng = np.random.default_rng(0)
    layers = [(rng.normal(0, s, (o, i)).astype(np.float32), rng.normal(0, .1, o).astype(np.float32), act)
              for i, o, s, act in ((20, 64, .2, "elu"), (64, 64, .12, "elu"), (64, 4, .15, "tanh"))]
    actor = dict(layers=layers, mean=np.zeros(20, np.float32), std=np.ones(20, np.float32))
    obs = (rng.normal(0, 1, (6000, 8)) @ rng.normal(0, .4, (8, 20))).astype(np.float32)   # correlated, like real sensors
    fit, held = obs[:5000], obs[5000:]
    plain = X.quantize(actor, fit)
    before = [l["Wq"].copy() for l in plain["layers"]]
    refit = X.refit_output(plain, actor, fit)
    err = [np.abs(X.Int8Actor(q)(held) - X.fp32_forward(actor, held)).mean() for q in (plain, refit)]
    assert err[1] < err[0], err
    assert all(np.array_equal(a, l["Wq"]) for a, l in zip(before, plain["layers"])), "the input brain must not change"
    assert refit["layers"][-1]["Wq"].dtype == np.int8
