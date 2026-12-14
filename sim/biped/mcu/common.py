"""Shared pieces for the on-robot (ESP32) policy track.

Everything here uses only what the chip has: obs_mode="mcu" (IMU, gyro heading, distance sensor(s), gait state,
servo targets, the commanded mode) and action_mode="residual" (corrections on top of the tuned gait; zero = plain gait).

    SCENARIOS        the benchmark scenarios a no-laptop robot must handle (find-the-mug needs the camera: excluded)
    make_env(...)    one scenario as a BipedEnv in on-robot mode, single beam or VL53L5CX 8x8 grid
    MixEnv           gym env that samples a scenario every episode (for multi-task training)
    oracle_residual  the privileged teacher's (v, w) converted to residual actions (for distillation / DAgger)
    evaluate(...)    run any actor callable obs -> action on held-out seeds and summarise like the Dream Lab benchmark
"""
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark as B  # noqa: E402
import controllers as C  # noqa: E402
from biped_env import BipedEnv  # noqa: E402

SCENARIOS = [s for s in B.SCENARIOS if s["id"] != "goto"]
SID = [s["id"] for s in SCENARIOS]

# Benchmark v2: new scenarios on top of the original six. They reuse the existing task modes, so every brain already
# trained can be scored on them unchanged. "train" ones are open for training future brains; "heldout" ones must never
# be trained on: they measure generalisation (new physics, broken sensors, unseen furniture).
SCENARIOS_V2 = [
    dict(id="slope", world="slope", task="walk", split="train", title="Walk up or down a 5-10 deg slope",
         goal="Walk straight on a tilted board without tipping or falling off."),
    dict(id="push", world="desk", task="walk", split="train", perturb=dict(push=(0.15, 0.35)), world_params=dict(desk_x=1.6, desk_y=1.6),
         title="Walk while being shoved", goal="Keep walking on a big desk while side shoves hit every 2-4 s."),
    dict(id="plank", world="plank", task="walk", split="train", episode_s=30, title="Cross a narrow plank",
         goal="Walk along a 12 cm wide plank 75 cm up without falling off either side."),
    dict(id="deadend", world="deadend", task="patrol", split="train", episode_s=40, title="Escape a dead end",
         goal="Patrol a nook boxed in by walls on three sides for 40 s without going off the open edge."),
    dict(id="edge_weak", world="desk", task="edge", split="heldout", perturb=dict(weak=0.7),
         title="Desk edge with tired servos", goal="The edge task with 30% weaker servos (low battery, worn gears)."),
    dict(id="edge_fault", world="desk", task="edge", split="heldout", perturb=dict(tof_fault=0.08),
         title="Desk edge with a glitchy sensor", goal="The edge task while 8% of distance readings drop out."),
    dict(id="edge_newdesk", world="desk", task="edge", split="heldout", perturb=dict(desk_rand=True),
         title="Edges of unseen desks", goal="The edge task on desks from 50 x 35 to 120 x 80 cm."),
    dict(id="room_weak", world="room", task="walk", split="heldout", perturb=dict(weak=0.7, push=(0.1, 0.25)), episode_s=30,
         title="Room floor, tired and shoved", goal="Cross the room floor with weaker servos and occasional shoves."),
]
# Task arena (beyond walking): objects on a desk, seen through the on-chip colour-blob detector + the 8x8 grid.
# Each has its own observation block (18 extra numbers), so these brains are trained per task family.
SCENARIOS_TASKS = [
    dict(id="dock", world="arena", task="dock", split="tasks", title="Dock on the pad",
         goal="Walk onto a 9 x 9 cm green paper pad and stop on it."),
    dict(id="pushbox", world="arena", task="push", split="tasks", title="Push the box to the pad",
         goal="Push a 4.5 cm, 20 g cardboard cube onto the pad without pushing it off the desk."),
    dict(id="follow", world="arena", task="follow", split="tasks", title="Follow the ball",
         goal="Stay 8-25 cm behind a slowly moving ball, facing it, for 60% of 40 s."),
    dict(id="dodge", world="arena", task="dodge", split="tasks", title="Cross without getting hit",
         goal="Cross a 1 m desk to the pad while a ball rolls across the path every few seconds."),
]
# Arena v2 (8-slot task input, 22 extra numbers): four more tasks on the same parts, plus dim-light versions.
SCENARIOS_TASKS8 = [
    dict(id="dock8", world="arena", task="dock", split="tasks8", world_params=dict(arena8=True), title="Dock (8-task brain)",
         goal="Walk onto the green pad and stop on it."),
    dict(id="pushbox8", world="arena", task="push", split="tasks8", world_params=dict(arena8=True), title="Push the box (8-task brain)",
         goal="Push the red cube onto the green pad."),
    dict(id="follow8", world="arena", task="follow", split="tasks8", world_params=dict(arena8=True), title="Follow (8-task brain)",
         goal="Stay 8-25 cm behind the moving ball."),
    dict(id="dodge8", world="arena", task="dodge", split="tasks8", world_params=dict(arena8=True), title="Dodge (8-task brain)",
         goal="Cross to the pad without getting hit."),
    dict(id="patrol_dock", world="arena", task="patrol_dock", split="tasks8", title="Patrol, then go home",
         goal="Explore the desk for 25 s, then walk back onto the green pad."),
    dict(id="seek_box", world="arena", task="seek_box", split="tasks8", title="Find the red box",
         goal="Go to the red box and stop in front of it, ignoring the orange ball."),
    dict(id="seek_ball", world="arena", task="seek_ball", split="tasks8", title="Find the orange ball",
         goal="Go to the orange ball and stop in front of it, ignoring the red box."),
    dict(id="line", world="arena", task="line", split="tasks8", title="Follow the tape line",
         goal="Follow a strip of blue tape across the desk to its end, staying within 4 cm on average."),
    dict(id="dock_dim", world="arena", task="dock", split="heldout8", world_params=dict(arena8=True), perturb=dict(dim=1.0),
         title="Dock in dim light", goal="Dock with the camera in a dim room: more missed frames, noisier blobs."),
    dict(id="seek_dim", world="arena", task="seek_box", split="heldout8", perturb=dict(dim=1.0),
         title="Find the box in dim light", goal="Find the red box in a dim room."),
]
# Benchmark v3 worlds: more homes, walking tasks, scored by every walking brain unchanged.
SCENARIOS_V3 = [
    dict(id="kitchen_edge", world="kitchen", task="edge", split="heldout", episode_s=30, title="Kitchen counter edge",
         goal="Walk on a granite counter and stop before the front drop or the sink hole."),
    dict(id="kitchen_walk", world="kitchen", task="walk", split="train", episode_s=30, title="Walk the kitchen counter",
         goal="Walk along a counter with a chopping board, jar, kettle base and a wet patch without tipping."),
    dict(id="clutter", world="clutter", task="walk", split="train", episode_s=30, title="Cluttered floor",
         goal="Cross a floor with cables, book stacks, pens, a sock and toy blocks without tipping."),
    dict(id="stairs_edge", world="stairs", task="edge", split="heldout", episode_s=30, title="Top of the stairs",
         goal="Walk across a landing rug and stop before the 17 cm step."),
]
SCN = {s["id"]: s for s in B.SCENARIOS + SCENARIOS_V2 + SCENARIOS_TASKS + SCENARIOS_TASKS8 + SCENARIOS_V3}
SID_V2 = [s["id"] for s in SCENARIOS_V2]
SID_TASKS = [s["id"] for s in SCENARIOS_TASKS]
TASK_OK = dict(dock="docked", push="pushed", follow="followed", dodge="crossed", patrol_dock="docked", seek_box="found",
               seek_ball="found", line="line_done")
SID_TASKS8 = [s["id"] for s in SCENARIOS_TASKS8 if s["split"] == "tasks8"]


# Which sim robot: "biped" (v3.1, 4 servos) or "biped_plus" (v3.2, + 2 knee servos). An environment variable, so the
# spawned worker processes of the trainers pick it up too.
ROBOT = os.environ.get("GAZEMATE_ROBOT", "biped")
# Training-run seed (GAZEMATE_SEED). Repeats of one method use seeds 0, 1, 2...: each shifts every training rollout
# seed and the network initialisation, never the evaluation seeds, so repeats are comparable and their spread is real.
SEED = int(os.environ.get("GAZEMATE_SEED", "0"))
SEED_OFF = 1_000_000 * SEED


def seed_all():
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
    except ImportError:
        pass


def make_env(sid, grid=False, cam_edge=False, **kw):
    scn = SCN[sid]
    if scn.get("episode_s"):
        kw.setdefault("episode_s", scn["episode_s"])
    if scn.get("perturb"):
        kw.setdefault("perturb", scn["perturb"])
    if scn.get("world_params"):
        kw.setdefault("world_params", scn["world_params"])
    kw.setdefault("robot", ROBOT)
    return BipedEnv(task=scn["task"], world=scn["world"], obs_mode="mcu", action_mode="residual",
                    tof_grid=grid, cam_edge=cam_edge, **kw)


class MixEnv(gym.Env):
    """Samples one scenario per episode. All scenarios share the same observation/action layout."""
    def __init__(self, grid=False, sids=None, seed=0, cam_edge=False):
        self.sids = list(sids or SID)
        self.envs = {s: make_env(s, grid, cam_edge=cam_edge) for s in self.sids}
        e0 = self.envs[self.sids[0]]
        self.observation_space, self.action_space = e0.observation_space, e0.action_space
        self.rng = np.random.default_rng(seed)
        self.cur = e0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cur = self.envs[self.sids[self.rng.integers(len(self.sids))]]
        return self.cur.reset(seed=int(self.rng.integers(1 << 30)), options=options)

    def step(self, a):
        return self.cur.step(a)


def oracle_residual(a_cmd, v_cmd=1.0):
    """Teacher command (v, w) -> residual action [speed, turn, tilt, period]."""
    v, w = float(a_cmd[0]), float(a_cmd[1])
    a0 = -1.0 if v <= 0.05 else float(np.clip(v / v_cmd - 1.0, -1.0, 0.0))
    return np.array([a0, float(np.clip(w / 0.6, -1, 1)), 0.0, 0.0], np.float32)


class OracleResidual:
    def __init__(self, task, seed=0):
        self.o = C.Oracle(task, 2, seed)

    def reset(self, info):
        self.o.reset(info)

    def __call__(self, obs, info):
        return oracle_residual(self.o.act(obs, None, info))


def run(env, policy, seed, oracle=None, options=None):
    """One episode. policy(obs) -> action. Returns (result dict, [(obs, teacher_action)] if oracle given)."""
    obs, info = env.reset(seed=seed, options=options)
    if hasattr(policy, "reset"):
        policy.reset()
    if oracle is not None:
        oracle.reset(info)
    pairs, done, ret, steps = [], False, 0.0, 0
    x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
    while not done:
        if oracle is not None:
            pairs.append((obs.copy(), oracle(obs, info)))
        obs, r, term, trunc, info = env.step(policy(obs))
        ret += r
        steps += 1
        done = term or trunc
    dx, dy = info["x"] - x0, info["y"] - y0
    res = dict(seed=seed, ret=float(ret), t=steps / env.control_hz, outcome=info["outcome"], tipped=bool(info["tipped"]), fell=bool(info["fell_off"]),
               reflex=bool(info["reflex_events"] > 0), margin=float(info["toe_to_edge"]),
               fwd=float(dx * np.cos(yaw0) + dy * np.sin(yaw0)), side=float(abs(-dx * np.sin(yaw0) + dy * np.cos(yaw0))),
               dyaw=float(abs(np.degrees(np.arctan2(np.sin(info["yaw"] - yaw0), np.cos(info["yaw"] - yaw0))))),
               coverage=len(env.visited) * 0.0025, step_h=info["step_h"], target=info["target_dist"], warned=bool(info["warning"]))
    return res, pairs


def evaluate(policy, grid=False, n=20, seed0=5000, sids=None, cam_edge=False):
    """Same seeds and summary as the Dream Lab benchmark. Returns {sid: summary}."""
    out = {}
    for sid in (sids or SID):
        scn = SCN[sid]
        env = make_env(sid, grid, cam_edge=cam_edge)
        # Stratified step lanes ensure both safe 0.5 cm drops (lane 0) and big drops are always evaluated.
        n_lanes = len(env.wspec.get("lanes", [])) if scn["task"] == "step" else 0
        rows = [run(env, policy, seed0 + k, options={"lane": k % n_lanes} if n_lanes else None)[0] for k in range(n)]
        out[sid] = B.summarize(scn, rows)
    return out


def score(summary):
    """One number for model selection: successes minus falls and tip-overs, over all scenarios."""
    return int(sum(v["success"] - 2 * v["falls"] - v["tips"] for v in summary.values()))
