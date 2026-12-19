"""The simulator builds, steps and gives the brain the inputs it expects."""
import math

import numpy as np
import pytest

import common as K
from biped_env import BLOB_MEM_S, BLOBS, mem_u


@pytest.mark.parametrize("sid", ["edge", "rough", "dock8", "line", "patrol_dock", "seek_ball"])
def test_reset_and_step(sid):
    if sid not in K.SCN:
        pytest.skip(f"no scenario {sid}")
    env = K.make_env(sid, grid=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert np.all(np.isfinite(obs))
    for _ in range(5):
        obs, r, term, trunc, info = env.step(np.zeros(env.action_space.shape, np.float32))
        assert np.all(np.isfinite(obs)) and math.isfinite(r)


def test_blob_memory_dead_reckoning():
    assert mem_u(0.0, 0.0) == pytest.approx(0.0)
    assert mem_u(0.5, 0.0) == pytest.approx(0.5)
    assert mem_u(0.0, 0.3) > 0          # robot turned left -> the object is now to the right (u > 0)
    assert mem_u(0.0, -0.3) < 0
    assert abs(mem_u(0.9, 3.0)) <= 4.0  # clipped far outside the view


def test_every_arena_task_has_two_slots():
    for task, slots in BLOBS.items():
        assert len(slots) == 2, task
    assert BLOB_MEM_S > 0


@pytest.mark.slow
def test_line_expert_follows_the_tape():
    env = K.make_env("line", grid=True)
    oracle = K.OracleResidual(env.task, 5000)
    obs, info = env.reset(seed=5000)
    oracle.reset(info)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(oracle(obs, info))
        done = term or trunc
    assert info["outcome"] == "line_done"


def _latched_gait():
    import gait as G
    g = G.GaitEngine()
    for _ in range(10):
        g.step(0.02, 1.0, 0.0, tof=g.tof_desk + 0.2)       # no desk ahead: the edge reflex latches
    assert g.edge
    return g


def test_edge_latch_clears_when_a_network_turns():
    """A network's "stop" is 0.002, not 0. Turning away with the desk in view must still release the latch."""
    g = _latched_gait()
    for _ in range(60):
        g.step(0.02, 0.002, 0.6, tof=g.tof_desk)
    assert not g.edge


def test_edge_latch_holds_while_standing_still():
    g = _latched_gait()
    for _ in range(200):
        g.step(0.02, 0.002, 0.01, tof=g.tof_desk)          # a tiny turn command is not turning away
    assert g.edge
