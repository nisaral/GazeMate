"""Export everything the Dream Lab's live simulation needs to run the twin in the browser (MuJoCo WebAssembly).

For each world: the exact MJCF (with the VL53L5CX grid sensors, which don't change the physics), the settled start
state, the world geometry for rendering, sensor/actuator addresses. Plus the tuned gait, the SG90 servo model, the
residual mapping, and every trained on-robot actor found in checkpoints/mcu/ (fp32 layers + int8 weights), so the
browser runs exactly what the ESP32 would.

    python sim/biped/export_live.py
Writes docs/sim/live/<world>.xml, <world>.json, brains.json.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "mcu"))
import benchmark as Bm  # noqa: E402
import model as bm  # noqa: E402
from biped_env import BipedEnv, tuned_gait  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "sim" / "live"
WORLDS = [("desk", "edge"), ("study_table", "patrol"), ("bed", "patrol"), ("steps", "step"), ("rough", "walk"), ("room", "walk")]
TITLES = dict(desk="Plain desk (edge stop)", study_table="Study table", bed="Bed (soft)", steps="Step bench", rough="Rough desk", room="Room floor")
TASK_IX = ["walk", "edge", "step", "patrol", "goto"]

# method metadata for the brain picker (family, year, one-liner)
META = {
    "distill": ("Teacher-student (DAgger)", 2011, "Privileged teacher -> small student on the robot's own sensors"),
    "flowstudent": ("Flow-matching teacher -> student", 2026, "Flow policy distilled on-policy into the tiny actor"),
    "wmteacher": ("World-model planner teacher -> student", 2026, "Planning in imagination off the chip, distilled into the tiny actor"),
    "wmteacher2": ("World-model planner teacher v2 -> student", 2026, "Longer imagination, stop plans, event replay; distilled"),
    "wam": ("World-action model teacher -> student", 2026, "Generates future sensing and actions together; distilled"),
    "wmteacher3": ("World-model planner teacher v3 -> student", 2026, "Crisp stop decisions + stop-hold input; distilled"),
    "wam2": ("World-action model v2 teacher -> student", 2026, "FiLM-conditioned, no spin bias; distilled"),
    "wam3": ("World-action model v3 teacher -> student", 2026, "Temporal ensembling, wider student, quantization-aware training"),
    "wam4": ("World-action model v4 (v2 terrain)", 2026, "WAM v3 trained on benchmark v2 slopes, shoves and planks"),
    "wam5": ("World-action model v5 (v2 terrain)", 2026, "WAM v3 repeat on benchmark v2 scenarios"),
    "wam_res": ("ResWAM teacher -> student", 2026, "Delta-observation residual WAM (obs_{t+k} - obs_t); distilled"),
    "wam_cam": ("ResWAM + camera edge -> student", 2026, "Single-beam ToF + OV2640 4-column visual desk-edge strip"),
    "ppo_res": ("PPO, residual", 2017, "Model-free baseline; corrections on top of the tuned gait"),
    "ars": ("ARS, linear", 2018, "One matrix: the cheapest possible policy"),
    "td3": ("FastTD3-style", 2025, "Parallel off-policy RL"),
    "sac": ("FastSAC / FlashSAC-style", 2026, "Entropy-regularised off-policy RL"),
    "crossq": ("CrossQ", 2024, "Batch-normalised critics, no target networks"),
    "tdmpc": ("TD-MPC2 actor", 2024, "Policy prior of a decoder-free latent world model"),
    "jepa": ("JEPA actor", 2025, "Actor trained in a self-supervised latent world model"),
    "jepa_sigma": ("JEPA-Sigma actor", 2026, "JEPA + inverse/backward dynamics (Sigma-LeWM)"),
}


def world_pack(world, task):
    env = BipedEnv(task=task, world=world, obs_mode="mcu", action_mode="residual", tof_grid=True, randomize=False)
    env.reset(seed=7)
    m, d = env.model, env.data
    xml = bm.build_xml(env.model_params, env.wspec)
    (OUT / f"{world}.xml").write_text(xml)
    Bm.export_world(env, OUT / f"{world}_geom.json")
    sid = lambda n: int(m.sensor_adr[m.sensor(n).id])
    meta = dict(world=world, task=task, task_ix=TASK_IX.index(task), title=TITLES[world], info=env.wspec["info"],
                qpos=d.qpos.tolist(), qvel=[0.0] * m.nv, yaw0=float(env.yaw0), z0=float(env.z0),
                tof_desk=float(env.gait.tof_desk), grid0=env.grid0.ravel().tolist(),
                adr=dict(tof=sid("tof"), gyro=sid("imu_gyro"), grid=[sid(f"tg{r}{c}") for r in range(8) for c in range(8)],
                         joint_qpos=[int(m.joint(n).qposadr[0]) for n in ("hip_L", "hip_R", "ankle_L", "ankle_R")],
                         bodies={b: int(m.body(b).id) for b in Bm.BODIES}, torso=int(m.body("torso").id)),
                substeps=env.sub, target=env.wspec.get("target"))
    (OUT / f"{world}.json").write_text(json.dumps(meta))


def brains():
    gp = tuned_gait()
    out = dict(gait={k: (list(v) if isinstance(v, tuple) else v) for k, v in gp.items()},
               servo=dict(speed=10.5, deadband=math.radians(0.5), backlash=math.radians(2.0)),
               residual=dict(turn=0.6, ankle=0.3, period=0.3), brains=[])
    ck = ROOT / "checkpoints" / "mcu"
    for rep_path in sorted(ck.glob("*.json")):
        rep = json.loads(rep_path.read_text())
        meth, sensor = rep.get("method"), rep.get("sensor")
        npz, pt = ck / f"{rep_path.stem}.npz", ck / f"{rep_path.stem}.pt"
        if meth not in META or rep.get("stale") or rep.get("robot", "biped") != "biped" or rep.get("cam_edge"):
            continue
        if any(x in ("dock", "pushbox", "follow", "dodge", "dock8", "pushbox8", "follow8", "dodge8", "patrol_dock", "seek_box", "seek_ball", "line", "dock_dim", "seek_dim") for x in rep.get("sids", [])):
            continue
        if not npz.exists() and pt.exists() and meth in ("tdmpc", "jepa", "jepa_sigma"):
            import torch
            import wm_actor
            D = BipedEnv(task="edge", obs_mode="mcu", action_mode="residual", tof_grid=sensor == "grid").observation_space.shape[0]
            mdl = wm_actor.build(meth, D)
            mdl.load_state_dict(torch.load(pt, map_location="cpu"))
            ch = mdl.chain()
            np.savez(npz, layers=np.array(ch["layers"], dtype=object), mean=ch["mean"], std=ch["std"])
        if not npz.exists():
            continue
        d = np.load(npz, allow_pickle=True)
        if "layers" in d:
            layers = [dict(W=np.asarray(W, np.float32).round(6).tolist(), b=np.asarray(b, np.float32).round(6).tolist(), act=act) for W, b, act in d["layers"]]
            mean, std = d["mean"], d["std"]
        elif "M" in d:                                                   # ARS linear
            layers = [dict(W=d["M"].astype(np.float32).round(6).tolist(), b=[0.0] * d["M"].shape[0], act="none")]
            mean, std = d["mean"], d["std"]
        else:
            continue
        fam, year, desc = META[meth]
        out["brains"].append(dict(id=f"{meth}_{sensor}", method=meth, family=fam, year=year, desc=desc, sensor=sensor,
                                  layers=layers, mean=np.asarray(mean).round(6).tolist(), std=np.asarray(std).round(6).tolist(),
                                  score_int8=rep.get("score_int8"), cost=rep.get("cost")))
    (OUT / "brains.json").write_text(json.dumps(out))
    return len(out["brains"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for w, t in WORLDS:
        world_pack(w, t)
        print("exported", w)
    print("brains:", brains())
