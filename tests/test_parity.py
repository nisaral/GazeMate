"""Parity checks keeping the Python simulator, C++ firmware, and evaluation contracts locked in sync."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import common as K
import twin_fit as TF
from biped_env import BipedEnv

ROOT = Path(__file__).resolve().parents[1]
INO = (ROOT / "firmware" / "gazemate_walker" / "gazemate_walker.ino").read_text(encoding="utf8")
LOGGER_H = (ROOT / "firmware" / "gazemate_walker" / "logger.h").read_text(encoding="utf8")


def _firmware_obs_dim(nservo, grid, cam_edge, arena_slots):
    # Must reflect the exact block structure and order in gazemate_walker.ino::buildObs().
    base = 10 + nservo + 1 + 5 + 1 + 4  # roll, pitch, 3*gyro, tof, edge, sin, cos, act, nservo*q, roll5, 5*mode, hdg, 4*prevAct
    return base + (16 if grid else 0) + (4 if cam_edge else 0) + (arena_slots + 14 if arena_slots else 0)


@pytest.mark.parametrize("robot,nservo", [("biped", 4), ("biped_plus", 6)])
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("cam_edge", [False, True])
@pytest.mark.parametrize("task,arena_slots", [("walk", 0), ("dock", 4), ("dock8", 8)])
def test_obs_dim_and_order_match_firmware(robot, nservo, grid, cam_edge, task, arena_slots):
    env_task = "dock" if task == "dock8" else task
    wp = {"arena8": True} if task == "dock8" else None
    env = BipedEnv(task=env_task, robot=robot, obs_mode="mcu", action_mode="residual",
                   tof_grid=grid, cam_edge=cam_edge, world_params=wp)
    assert env.observation_space.shape == (_firmware_obs_dim(nservo, grid, cam_edge, arena_slots),)
    o, _ = env.reset(seed=0)
    assert o.shape == (_firmware_obs_dim(nservo, grid, cam_edge, arena_slots),)
    assert np.all(np.isfinite(o))

    # Also verify block ordering in buildObs() matches BipedEnv._obs(): grid -> camEdge -> arena.
    fn = INO.split("int buildObs(", 1)[1].split("bool brainReady(", 1)[0]
    i_grid = fn.index("if (withGrid)")
    i_edge = fn.index("if (withCamEdge)")
    i_arena = fn.index("if (withArena)")
    assert i_grid < i_edge < i_arena


def test_cam_edge_bounded():
    env = BipedEnv(task="edge", obs_mode="mcu", action_mode="residual", tof_grid=False, cam_edge=True)
    o, _ = env.reset(seed=1)
    ce = o[-4:]
    assert np.all((ce >= 0.0) & (ce <= 1.0))


def test_twin_script_matches_firmware():
    m = re.search(r"Ph ph\[NPH\] = \{(.*?)\};", LOGGER_H, re.S)
    assert m, "TwinScript::ph not found in logger.h"
    rows = re.findall(r"\{\s*([-\d.f]+)\s*,\s*([-\d.f]+)\s*,\s*([-\d]+)\s*,\s*([-\d.f]+)\s*,\s*([-\d.f]+)\s*\}", m.group(1))
    fw = [(float(a), float(b), int(j), float(amp.rstrip("f")), float(v.rstrip("f"))) for a, b, j, amp, v in rows]
    assert fw == TF.TWIN_SCRIPT


def test_step_eval_covers_small_and_big_drops():
    s = K.evaluate(lambda o: np.zeros(4, np.float32), grid=False, n=8, sids=["step"])["step"]
    d_ok, d_tot = map(int, s["descended"].split("/"))
    w_ok, w_tot = map(int, s["warned"].split("/"))
    assert d_tot >= 1 and w_tot >= 1


@pytest.mark.parametrize("plus", [False, True])
def test_gait_cpp_parity(plus):
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    cmd = [sys.executable, str(ROOT / "firmware" / "gazemate_walker" / "test" / "gait_parity.py")]
    if plus:
        cmd.append("--plus")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
