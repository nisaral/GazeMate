"""Export the simulator's worlds for the in-browser live sim (docs/sim/play/), which runs real MuJoCo physics in the
browser via the official WebAssembly build.

    python tools/export_play.py
Writes docs/sim/play/models/<world>_<robot>[_grid].json: the MJCF XML, the settled standing pose (same spawn logic as
the Python simulator), and the addresses the page needs (joints, sensors, torso), plus models/index.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "biped"))
from biped_env import BipedEnv, tuned_gait  # noqa: E402
from gait import GAIT_DEFAULTS  # noqa: E402

OUT = ROOT / "docs" / "sim" / "play" / "models"
WORLDS = [("desk", "Plain desk", dict(desk_x=1.2, desk_y=0.8)), ("rough", "Rough desk", None), ("room", "Room floor", None),
          ("study_table", "Study table", None), ("kitchen", "Kitchen counter", None), ("clutter", "Cluttered floor", None),
          ("stairs", "Top of the stairs", None), ("slope", "Slope", None), ("plank", "Narrow plank", None)]


def export(world, title, wp, robot, grid):
    env = BipedEnv(task="walk", world=world, robot=robot, randomize=False, obs_mode="mcu", action_mode="residual",
                   tof_grid=grid, world_params=wp)
    env.reset(seed=3)
    m = env.model
    sens = {m.sensor(i).name: int(m.sensor_adr[i]) for i in range(m.nsensor)}
    gp = dict(GAIT_DEFAULTS, **tuned_gait())
    if robot == "biped_plus" and (ROOT / "sim" / "biped" / "gait_plus.json").exists():
        gp.update({k: v for k, v in json.loads((ROOT / "sim" / "biped" / "gait_plus.json").read_text()).items() if k != "score"})
        gp["knees"] = True
    gp = {k: (list(v) if isinstance(v, tuple) else v) for k, v in gp.items()}
    tag = f"{world}_{robot}" + ("_grid" if grid else "")
    meta = dict(world=world, title=title, robot=robot, grid=grid, info=env.wspec.get("info", ""), xml=env.xml if hasattr(env, "xml") else None,
                qpos0=env.data.qpos.round(6).tolist(), timestep=float(m.opt.timestep), nj=env.nj,
                joint_qadr=[int(a) for a in env.joint_qadr], joint_dadr=[int(m.jnt_dofadr[m.joint(n).id]) for n in
                                                                       ("hip_L", "hip_R", "ankle_L", "ankle_R", "knee_L", "knee_R")[:env.nj]],
                torso_body=int(env.torso_id), sensors=sens, tof_desk=float(env.gait.tof_desk), gait=gp,
                grid0=(np.asarray(env.grid0).ravel().round(4).tolist() if grid else None), top=float(env.wspec["top"]))
    if meta["xml"] is None:
        raise SystemExit("BipedEnv does not keep its XML; add self.xml = xml in BipedEnv._build")
    (OUT / f"{tag}.json").write_text(json.dumps(meta))
    return dict(file=f"{tag}.json", world=world, title=title, robot=robot, grid=grid, kb=round(len(json.dumps(meta)) / 1024))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = []
    for world, title, wp in WORLDS:
        for robot in ("biped", "biped_plus"):
            for grid in (False, True):
                idx.append(export(world, title, wp, robot, grid))
                print(idx[-1])
    (OUT / "index.json").write_text(json.dumps(idx, indent=1))


if __name__ == "__main__":
    main()
