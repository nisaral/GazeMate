"""Replay a real run in the simulator, side by side.

Takes a run recorded on the robot (robot page -> Record -> Download), feeds the same walk/turn commands to the
simulated robot at 50 Hz, and compares what the two felt: tilt, turn rate, distance sensor. Big differences show where
the twin is wrong (fix them with twin_fit.py) and where a brain will behave differently on the real robot.

    python sim/biped/replay_real.py gazemate_run.json                 # prints the comparison
    python sim/biped/replay_real.py gazemate_run.json --calib sim/biped/robot_calib.json
Writes <log>_replay.json: both traces at 10 Hz plus the error numbers. Open it in the Dream Lab, Real runs.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin_fit as TF  # noqa: E402

KEYS = ("roll", "pitch", "gz", "tof")


def replay(log, calib=None, world="desk"):
    from biped_env import BipedEnv
    cols = log["cols"]; ix = {c: i for i, c in enumerate(cols)}
    R = np.asarray(log["rows"], dtype=float)
    robot = "biped_plus" if log.get("robot") == "biped_plus" else "biped"
    env = BipedEnv(task="walk", world=world, robot=robot, randomize=False, obs_mode="mcu", action_mode="residual",
                   world_params=dict(desk_x=1.6, desk_y=1.6), calib=calib)
    env.reset(seed=0)
    if calib:
        p = dict(dict(servo_speed_rad_s=10.5, backlash_deg=2, kp_scale=1, torque_scale=1, friction_scale=1, mass_scale=1), **calib)
        m, nom = env.model, env.nom
        m.body_mass[env.torso_id] = nom["mass"][env.torso_id] * p["mass_scale"]
        m.geom_friction[:, 0] = nom["friction"][:, 0] * p["friction_scale"]
        m.actuator_gainprm[:, 0] = nom["gain"] * p["kp_scale"]; m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]
        m.actuator_forcerange[:] = nom["force"] * p["torque_scale"]
        env.servo.speed = p["servo_speed_rad_s"]
    m, d = env.model, env.data
    dt = 1.0 / log.get("hz", 50)
    sub = max(1, int(round(dt / m.opt.timestep)))
    sim = {k: [] for k in KEYS}
    for row in R:
        s = env._sense()
        v, w = row[ix["v"]], row[ix["w"]]
        q = env.gait.step(dt, v, w, s["roll"], s["pitch"], s["tof"])
        if q is None:
            q = [d.qpos[i] for i in env.joint_qadr]
        d.ctrl[:] = env.servo.apply(list(q), dt)
        for _ in range(sub):
            mujoco.mj_step(m, d)
        for k, val in zip(KEYS, (s["roll"], s["pitch"], s["gyro"][2], s["tof"])):
            sim[k].append(float(val))
    real = {k: R[:, ix[k]] for k in KEYS}
    sim = {k: np.asarray(v) for k, v in sim.items()}
    err = {k: round(float(np.sqrt(np.mean((sim[k] - real[k]) ** 2))), 4) for k in KEYS}
    yaw_real, yaw_sim = float(np.sum(real["gz"]) * dt), float(np.sum(sim["gz"]) * dt)
    step = max(1, int(round(0.1 / dt)))
    t = (R[:, ix["ms"]] - R[0, ix["ms"]]) / 1000.0
    return dict(format="gazemate-replay-1", label=log.get("label"), robot=robot, calibrated=bool(calib),
                rmse=err, yaw_turned_deg=dict(real=round(np.degrees(yaw_real), 1), sim=round(np.degrees(yaw_sim), 1)),
                t=t[::step].round(2).tolist(), real={k: real[k][::step].round(4).tolist() for k in KEYS},
                sim={k: sim[k][::step].round(4).tolist() for k in KEYS},
                cmd=dict(v=R[::step, ix["v"]].round(2).tolist(), w=R[::step, ix["w"]].round(2).tolist()),
                edge=R[::step, ix["edge"]].astype(int).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--calib", default="")
    a = ap.parse_args()
    log = json.loads(Path(a.log).read_text())
    calib = json.loads(Path(a.calib).read_text()) if a.calib else None
    rep = replay(log, calib)
    out = Path(a.log).with_name(Path(a.log).stem + "_replay.json")
    out.write_text(json.dumps(rep))
    print(f"{len(rep['t'])} samples; RMSE real vs sim: " + ", ".join(f"{k} {v}" for k, v in rep["rmse"].items()))
    print(f"turned: real {rep['yaw_turned_deg']['real']} deg, sim {rep['yaw_turned_deg']['sim']} deg")
    print("wrote", out)


def fake_log(path, seconds=12, robot="biped"):
    """A synthetic run (the simulator pretending to be the robot) so the tools and the Dream Lab view can be tried
    before the hardware exists."""
    sim = TF.simulate(dict(servo_speed_rad_s=8.0, backlash_deg=3.0, kp_scale=0.85, torque_scale=0.9, friction_scale=1.0), robot, seed=3)
    n = len(sim["roll"])
    cols = ["ms", "roll", "pitch", "gx", "gy", "gz", "tof", "q0", "q1", "q2", "q3", "q4", "q5", "v", "w", "a0", "a1", "a2", "a3",
            "pad_u", "pad_v", "pad_vis", "pad_size", "box_u", "box_v", "box_vis", "box_size", "ball_u", "ball_v", "ball_vis", "ball_size",
            "tape_u", "tape_v", "tape_vis", "tape_size", "edge", "limp", "phase"]
    rows = []
    for i in range(n):
        _, v, ph = TF.script_at(i / 50, 6 if robot == "biped_plus" else 4)
        rows.append([i * 20, sim["roll"][i], sim["pitch"][i], sim["gx"][i], sim["gy"][i], sim["gz"][i], 0.093] + [0] * 6 +
                    [v, 0] + [0] * 4 + [0] * 16 + [0, 0, ph])
    Path(path).write_text(json.dumps(dict(format="gazemate-log-1", label="synthetic_twin", robot=robot, mass_g=152, hz=50,
                                          cols=cols, rows=rows, note="synthetic: simulator pretending to be the robot")))
    return path


if __name__ == "__main__":
    main()
