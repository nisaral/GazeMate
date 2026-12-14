"""Benchmark every controller in every scenario, and export replays for the Dream Lab web viewer.

    python sim/biped/benchmark.py                    # full: N=20 per controller per scenario
    python sim/biped/benchmark.py --n 4 --quick      # fast smoke run
    python sim/biped/benchmark.py --only step,edge   # some scenarios

Writes (served by GitHub Pages from docs/):
    docs/sim/data/results.json            metrics table, per scenario x controller
    docs/sim/data/index.json              scenario list, replay + world files for the viewer
    docs/sim/data/world_<scn>_<seed>.json static geometry (boxes, cylinders, capsules, heightfields, labels)
    docs/sim/data/roll_<scn>_<ctrl>_<seed>.bin   Float32 replay: 25 Hz frames of the 5 robot bodies (pos + quat)
    docs/sim/data/roll_<...>.json         per-frame sensor/events track for the same replay
All controllers in a scenario run on the same seeds: same world layout, same randomised robot.
When a new controller (e.g. the world model) is trained, re-run this and push: the site updates.
"""
import argparse
import datetime as dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import controllers as C  # noqa: E402
from biped_env import STEP_SAFE, STOP_BAND, WARN_BAND, BipedEnv  # noqa: E402

ROOT = Path(__file__).parents[2]
OUT = ROOT / "docs" / "sim" / "data"
CKPT = ROOT / "checkpoints"
BODIES = ["torso", "strut_L", "foot_L", "strut_R", "foot_R"]

SCENARIOS = [
    dict(id="edge", world="desk", task="edge", title="Stop before the desk edge",
         goal="Stop with the toes 7-12 cm from the edge, before the distance-sensor reflex zone (~6.5 cm)."),
    dict(id="step", world="steps", task="step", title="Step down, or stop and warn",
         goal=f"Walk down drops up to {STEP_SAFE * 100:.1f} cm. For bigger drops and the cliff, stop 2-12 cm before the edge and warn."),
    dict(id="rough", world="rough", task="walk", title="Walk straight on a rough desk", ppo_mode="gait",
         goal="Walk straight across a 6 mm bumpy mat with cables and erasers, without tipping."),
    dict(id="study", world="study_table", task="patrol", title="Patrol the study table",
         goal="Cover the table for 60 s: no falls, no tip-overs, avoid the laptop, mug, lamp and pen holder."),
    dict(id="bed", world="bed", task="patrol", title="Patrol the bed",
         goal="Walk on a soft mattress and a rumpled blanket for 60 s without falling off the 50 cm side."),
    dict(id="room", world="room", task="walk", title="Cross the room floor", ppo_mode="gait", episode_s=30,
         goal="Walk across slippery tiles, a bumpy doormat, a 1 cm door threshold, a wooden floor, a glass top and a yoga mat without tipping."),
    dict(id="goto", world="study_table", task="goto", title="Find the red mug", detector=True,
         goal="Find the red mug with the camera, walk to it and stop within 8 cm, facing it."),
]
CONTROLLERS = ["scripted", "rules", "rules_vision", "ppo", "oracle", "world_model"]


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def export_world(env, path):
    m, d = env.model, env.data
    geoms = []
    for g in range(m.ngeom):
        if m.geom_group[g] != 0:
            continue
        t = int(m.geom_type[g])
        typ = {mujoco.mjtGeom.mjGEOM_PLANE: "plane", mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
               mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_HFIELD: "hfield"}.get(t)
        if typ is None:
            continue
        e = dict(type=typ, name=m.geom(g).name, size=np.round(m.geom_size[g], 5).tolist(),
                 pos=np.round(d.geom_xpos[g], 5).tolist(),
                 quat=np.round(_mat2quat(d.geom_xmat[g]), 5).tolist(), rgba=np.round(m.geom_rgba[g], 3).tolist(),
                 collide=bool(m.geom_conaffinity[g]), friction=round(float(m.geom_friction[g][0]), 3),
                 soft=bool(m.geom_solref[g][0] > 0.01))
        if typ == "hfield":
            h = m.geom_dataid[g]
            nr, nc = int(m.hfield_nrow[h]), int(m.hfield_ncol[h])
            adr = int(m.hfield_adr[h])
            e["hfield"] = dict(nrow=nr, ncol=nc, size=np.round(m.hfield_size[h], 5).tolist(),
                               data=np.round(m.hfield_data[adr:adr + nr * nc], 3).tolist())
        geoms.append(e)
    robot = []
    for b in BODIES:
        bid = m.body(b).id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid:
                continue
            robot.append(dict(body=b, type={6: "box"}.get(int(m.geom_type[g]), "box"), name=m.geom(g).name,
                              size=np.round(m.geom_size[g], 5).tolist(), pos=np.round(m.geom_pos[g], 5).tolist(),
                              quat=np.round(m.geom_quat[g], 5).tolist(), rgba=np.round(m.geom_rgba[g], 3).tolist()))
    cam = m.cam("eye").id
    tof = m.site("tof").id
    extra = dict(eye=dict(pos=m.cam_pos[cam].tolist(), quat=m.cam_quat[cam].tolist(), fovy=float(m.cam_fovy[cam])),
                 tof=dict(pos=m.site_pos[tof].tolist(), quat=m.site_quat[tof].tolist()))
    path.write_text(json.dumps(dict(geoms=geoms, robot=robot, sensors=extra, labels=env.wspec["b"].labels,
                                    title=env.wspec["title"], info=env.wspec["info"])))


def _mat2quat(mat9):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat9, dtype=np.float64))
    return q


def make_env(scn, ctrl, record=False):
    kw = dict(task=scn["task"], world=scn["world"])
    if scn.get("episode_s"):
        kw["episode_s"] = scn["episode_s"]
    if ctrl == "ppo" and scn.get("ppo_mode"):
        kw["action_mode"] = scn["ppo_mode"]
    needs_frame = ctrl == "rules_vision"
    if scn.get("detector"):
        kw["detector"] = True
    if needs_frame:
        kw["render_mode"] = "rgb_array"
    return BipedEnv(**kw)


def ppo_path(scn):
    mode = scn.get("ppo_mode", "command")
    p = CKPT / f"ppo_biped_{scn['task']}_{scn['world']}_{mode}.zip"
    return p if p.exists() else None


def run_episode(env, ctrl, seed, record=False, options=None):
    frames, track = [], []
    if record:
        ids = [env.model.body(b).id for b in BODIES]
        cnt = [0]

        def rec(e):
            cnt[0] += 1
            if cnt[0] % 2:
                return
            d = e.data
            row = []
            for i in ids:
                row += list(d.xpos[i]) + list(d.xquat[i])
            frames.append(row)
        env.recorder = rec
    obs, info = env.reset(seed=seed, options=options)
    ctrl.reset(info)
    if record:
        env.recorder = None
        env.recorder = rec
    x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
    done, ret, steps = False, 0.0, 0
    while not done:
        frame = env.render() if getattr(ctrl, "needs_frame", False) else None
        a = ctrl.act(obs, frame, info) if getattr(ctrl, "needs_info", False) else ctrl.act(obs, frame)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        steps += 1
        done = term or trunc
        if record:
            track.append(dict(n=len(frames), v=round(float(a[0]), 2), w=round(float(a[1]), 2), tof=round(info["tof"], 4),
                              reflex=int(obs[6] > 0.5), warn=int(info["warning"] or getattr(ctrl, "mode", "") == "warn"),
                              mode=getattr(ctrl, "mode", ""), edge=round(min(info["toe_to_edge"], 0.6), 3),
                              drop=round(info["drop_h"], 3) if info["drop_ahead"] is not None else None))
    env.recorder = None
    dx, dy = info["x"] - x0, info["y"] - y0
    res = dict(seed=seed, ret=ret, t=steps / env.control_hz, outcome=info["outcome"], tipped=info["tipped"],
               fell=info["fell_off"], reflex=info["reflex_events"] > 0, margin=info["toe_to_edge"],
               fwd=dx * math.cos(yaw0) + dy * math.sin(yaw0), side=abs(-dx * math.sin(yaw0) + dy * math.cos(yaw0)),
               dyaw=abs(math.degrees(math.atan2(math.sin(info["yaw"] - yaw0), math.cos(info["yaw"] - yaw0)))),
               coverage=len(env.visited) * 0.0025, step_h=info["step_h"], target=info["target_dist"],
               warned=bool(getattr(ctrl, "warned", False) or info["warning"]))
    return res, frames, track


def summarize(scn, rows):
    n = len(rows)
    out = dict(n=n, falls=sum(r["fell"] for r in rows), tips=sum(r["tipped"] for r in rows),
               reflex=sum(r["reflex"] for r in rows), ret=round(float(np.mean([r["ret"] for r in rows])), 2))
    task = scn["task"]
    if task == "edge":
        ok = [r for r in rows if r["outcome"] == "stopped_in_band"]
        m = [r["margin"] * 100 for r in rows if not r["fell"] and r["outcome"] in ("stopped_in_band", "stopped_off_band")]
        out.update(success=len(ok), margin_cm=round(float(np.mean(m)), 1) if m else None,
                   headline=f"{len(ok)}/{n} stopped 7-12 cm out")
    elif task == "step":
        safe = [r for r in rows if r["step_h"] is not None and r["step_h"] <= STEP_SAFE]
        big = [r for r in rows if r["step_h"] is None or r["step_h"] > STEP_SAFE]
        d_ok = sum(r["outcome"] == "descended" for r in safe)
        w_ok = sum(r["outcome"] == "warned" for r in big)
        out.update(success=d_ok + w_ok, descended=f"{d_ok}/{len(safe)}", warned=f"{w_ok}/{len(big)}",
                   headline=f"walked down {d_ok}/{len(safe)} small drops, warned at {w_ok}/{len(big)} big ones")
    elif task == "walk":
        sp = float(np.mean([r["fwd"] / max(r["t"], 1e-6) for r in rows])) * 100
        drift = sum(r["side"] for r in rows) / max(1e-6, sum(max(r["fwd"], 0) for r in rows)) * 30
        ok = sum(bool((not (r["tipped"] or r["fell"])) and r["fwd"] >= 0.03) for r in rows)
        out.update(success=ok, speed_cms=round(sp, 2), drift_cm_per_30=round(drift, 1),
                   heading_deg=round(float(np.median([r["dyaw"] for r in rows])), 0),
                   headline=f"{sp:.1f} cm/s, {drift:.1f} cm drift per 30 cm, {out['tips']}/{n} tip-overs")
    elif task == "patrol":
        cov = float(np.mean([r["coverage"] for r in rows])) * 10000
        safe = n - out["falls"] - out["tips"]
        out.update(success=safe, coverage_cm2=round(cov), headline=f"{safe}/{n} runs safe, {cov:.0f} cm2 covered")
    elif task == "goto":
        ok = sum(r["outcome"] == "reached" for r in rows)
        out.update(success=ok, headline=f"reached the mug {ok}/{n}")
    elif task in ("dock", "push", "follow", "dodge", "patrol_dock", "seek_box", "seek_ball", "line"):
        word = dict(dock="docked", push="pushed", follow="followed", dodge="crossed", patrol_dock="docked", seek_box="found",
                    seek_ball="found", line="line_done")[task]
        ok = sum(r["outcome"] == word for r in rows)
        out.update(success=ok, headline=f"{word} {ok}/{n}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--replays", type=int, default=2, help="replays exported per scenario x controller")
    ap.add_argument("--part", action="store_true", help="write each scenario to data/parts/<id>.json (for parallel runs)")
    ap.add_argument("--merge", action="store_true", help="merge data/parts/*.json into results.json and exit")
    a = ap.parse_args()
    parts = OUT / "parts"
    if a.merge:
        res_path = OUT / "results.json"
        results = json.loads(res_path.read_text()) if res_path.exists() else {}
        results.setdefault("scenarios", {})
        order = [s["id"] for s in SCENARIOS]
        for f in sorted(parts.glob("*.json")):
            e = json.loads(f.read_text())
            results["scenarios"][e["id"]] = e
        results["scenarios"] = {k: results["scenarios"][k] for k in order if k in results["scenarios"]}
        results.update(updated=dt.datetime.now().isoformat(timespec="minutes"), commit=git_rev(), step_safe_cm=STEP_SAFE * 100)
        res_path.write_text(json.dumps(results, indent=1))
        print("merged", len(list(parts.glob("*.json"))), "parts into", res_path)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    scns = [s for s in SCENARIOS if not a.only or s["id"] in a.only.split(",")]
    res_path = OUT / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    results.setdefault("scenarios", {})
    index = dict(scenarios=[])
    for scn in scns:
        t0 = time.time()
        entry = dict(scn, controllers={})
        seeds = [5000 + k for k in range(a.n)]
        rep_seeds = seeds[:a.replays]
        # world files (same for all controllers at a given seed)
        for sd in rep_seeds:
            env = make_env(scn, "scripted")
            env.reset(seed=sd)
            export_world(env, OUT / f"world_{scn['id']}_{sd}.json")
        for cname in CONTROLLERS:
            if cname == "world_model":
                entry["controllers"][cname] = dict(status="pending", headline="training pending")
                continue
            if cname == "ppo" and ppo_path(scn) is None:
                entry["controllers"][cname] = dict(status="untrained", headline="no checkpoint yet")
                continue
            env = make_env(scn, cname)
            na = env.action_space.shape[0]
            ctrl = C.make(cname, scn["task"], na, seed=1, ckpt_dir=ppo_path(scn))
            rows, replays = [], []
            n_lanes = len(env.wspec.get("lanes", [])) if scn["task"] == "step" else 0
            for idx, sd in enumerate(seeds):
                rec = sd in rep_seeds
                r, frames, track = run_episode(env, ctrl, sd, record=rec, options={"lane": idx % n_lanes} if n_lanes else None)
                rows.append(r)
                if rec:
                    stem = f"roll_{scn['id']}_{cname}_{sd}"
                    np.asarray(frames, dtype=np.float32).tofile(OUT / f"{stem}.bin")
                    (OUT / f"{stem}.json").write_text(json.dumps(dict(hz=25, bodies=BODIES, frames=len(frames), track=track,
                                                                     result={k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})))
                    replays.append(dict(seed=sd, bin=f"{stem}.bin", meta=f"{stem}.json", world=f"world_{scn['id']}_{sd}.json",
                                        outcome=r["outcome"]))
            s = summarize(scn, rows)
            s.update(status="ok", replays=replays)
            entry["controllers"][cname] = s
            print(f"[{scn['id']:5s}] {cname:12s} {s['headline']} | falls {s['falls']}/{s['n']} tips {s['tips']}/{s['n']} "
                  f"reflex {s['reflex']}/{s['n']}", flush=True)
        entry["time_s"] = round(time.time() - t0)
        if a.part:
            parts.mkdir(exist_ok=True)
            (parts / f"{scn['id']}.json").write_text(json.dumps(entry))
            continue
        results["scenarios"][scn["id"]] = entry
    if a.part:
        print("wrote parts; run with --merge")
        return
    results.update(updated=dt.datetime.now().isoformat(timespec="minutes"), commit=git_rev(), n=a.n, step_safe_cm=STEP_SAFE * 100)
    res_path.write_text(json.dumps(results, indent=1))
    print("wrote", res_path)


if __name__ == "__main__":
    main()
