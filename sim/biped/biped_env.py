"""Gymnasium env for the GazeMate v3.1 desk biped (MuJoCo twin).

Timing, matching the real robot:
    physics 1 kHz  ->  gait engine + reflexes 50 Hz (on the ESP32)  ->  policy 10 Hz (laptop, over Wi-Fi)
    Wi-Fi latency: 0-2 policy ticks, randomised per episode.

Tasks
    walk    walk straight along the start heading on a big desk. Reward: forward speed, minus sideways
            speed and heading error. Tests the gait itself.
    edge    start 18-40 cm from a desk edge, roughly facing it. Walk towards it and stop with the toes
            7-12 cm from the edge, i.e. before the distance-sensor reflex zone (~6.5 cm). The reflex
            firing costs reward; walking off the desk ends the episode badly.
    patrol  cover as much of the desk as possible for 60 s with no falls and no reflex triggers.

Action modes
    command  [v, w]                         walk speed and turn rate in [-1, 1] (what /walk?v=&w= sends)
    gait     [v, w, d_ankle, d_hip, d_T]    plus +-40% changes to the tuned tilt, swing and period
    joint    [v, w, 4 joint residuals]      plus +-0.15 rad per servo on top of the gait

Observation (float32, 17 + action dims):
    roll, pitch, gyro x/y/z, tof (m), edge-reflex flag, gait phase sin/cos, gait activity,
    4 servo targets, stance-side proxy, foot-in-air flag, heading change since reset (integrated gyro,
    with a random 0-0.5 deg/s bias like an MPU6050), last action
Images: render() returns the 'eye' camera (OV2640 view) at render_size, for world-model data.

Privileged info (for rewards, evaluation and the overhead-phone metrics, never in obs):
    x, y, yaw, toe_to_edge, speed, tipped, fell_off, reflex_events, stopped
"""
import json
import math
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model as bm  # noqa: E402
from gait import GAIT_DEFAULTS, GaitEngine  # noqa: E402
from servo import ServoBank  # noqa: E402

GAIT_FILE = Path(__file__).with_name("gait_params.json")
TOE_X = 0.030          # front of the feet, ahead of the hips
REFLEX_ZONE = 0.065    # toe-to-edge distance at which the 45 deg beam crosses the edge
STOP_BAND = (0.07, 0.12)


def quat_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def tuned_gait():
    p = dict(GAIT_DEFAULTS)
    if GAIT_FILE.exists():
        p.update({k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(GAIT_FILE.read_text()).items()})
    return p


class BipedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, task="walk", action_mode="command", control_hz=10, gait_hz=50, randomize=True,
                 edge_reflex=True, latency_steps=(0, 2), render_mode=None, render_size=(120, 160),
                 episode_s=None, model_params=None, gait_params=None):
        assert task in ("walk", "edge", "patrol") and action_mode in ("command", "gait", "joint")
        self.task, self.action_mode, self.randomize, self.edge_reflex = task, action_mode, randomize, edge_reflex
        self.latency_range = latency_steps
        self.model_params = dict(model_params or {})
        if task == "walk":
            self.model_params.setdefault("desk_x", 1.6)
            self.model_params.setdefault("desk_y", 1.6)
        self.model = bm.load(self.model_params)
        self.data = mujoco.MjData(self.model)
        self.gait_hz, self.control_hz = gait_hz, control_hz
        self.gait_ticks = gait_hz // control_hz
        self.sub = int(round(1 / gait_hz / self.model.opt.timestep))
        self.episode_len = int((episode_s or {"walk": 15, "edge": 25, "patrol": 60}[task]) * control_hz)
        self.gait_base = dict(gait_params or tuned_gait())
        self.gait = GaitEngine(self.gait_base)
        self.servo = ServoBank()
        self.render_mode = render_mode
        self.renderer = mujoco.Renderer(self.model, *render_size) if render_mode else None
        na = {"command": 2, "gait": 5, "joint": 6}[action_mode]
        self.action_space = gym.spaces.Box(-1, 1, (na,), np.float32)
        self.observation_space = gym.spaces.Box(-5, 5, (17 + na,), np.float32)
        # nominal values for in-place domain randomisation
        m = self.model
        self.desk_gid = m.geom("desk").id
        self.leg_gids = [m.geom(f"desk_leg{i}").id for i in range(1, 5)]
        self.nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), friction=m.geom_friction.copy(),
                        gain=m.actuator_gainprm[:, 0].copy(), force=m.actuator_forcerange.copy())
        self.torso_id = m.body("torso").id
        self.sole_sites = [m.site("sole_L").id, m.site("sole_R").id]
        self.joint_qadr = [m.joint(n).qposadr[0] for n in ("hip_L", "hip_R", "ankle_L", "ankle_R")]

    @classmethod
    def from_params(cls, path, **kw):
        """Match the twin to a calibrated real robot (written by a future sim2real/calibrate_biped.py).
        Known keys: servo_speed_rad_s, backlash_deg, kp, torque_nm, friction, mass_g, latency_s, gait (dict)."""
        p = json.loads(Path(path).read_text())
        mp = kw.pop("model_params", {})
        for k_in, k_out, f in (("kp", "kp", 1), ("torque_nm", "torque", 1), ("friction", "friction", 1)):
            if p.get(k_in) is not None:
                mp[k_out] = p[k_in] * f
        if p.get("mass_g"):
            mp["torso_mass"] = p["mass_g"] / 1000 - 2 * 0.018
        if p.get("latency_s") is not None:
            lat = int(round(p["latency_s"] * kw.get("control_hz", 10)))
            kw.setdefault("latency_steps", (max(0, lat - 1), lat + 1))
        if p.get("gait"):
            kw["gait_params"] = dict(tuned_gait(), **p["gait"])
        env = cls(model_params=mp, **kw)
        if p.get("servo_speed_rad_s"):
            env.servo.speed = p["servo_speed_rad_s"]
        if p.get("backlash_deg") is not None:
            env.servo.backlash = [math.radians(p["backlash_deg"])] * 4
        return env

    # ---------------- helpers ----------------
    def _randomize_world(self):
        m, rng, nom = self.model, self.np_random, self.nom
        m.body_mass[:] = nom["mass"]
        m.body_inertia[:] = nom["inertia"]
        m.geom_friction[:] = nom["friction"]
        m.actuator_gainprm[:, 0] = nom["gain"]
        m.actuator_biasprm[:, 1] = -nom["gain"]
        m.actuator_forcerange[:] = nom["force"]
        if self.task == "walk":
            hx, hy = self.model_params["desk_x"] / 2, self.model_params["desk_y"] / 2
        else:
            hx, hy = rng.uniform(0.30, 0.50), rng.uniform(0.20, 0.35)
        m.geom_size[self.desk_gid][:2] = [hx, hy]
        for gid, (sx, sy) in zip(self.leg_gids, [(1, 1), (-1, 1), (1, -1), (-1, -1)]):
            m.geom_pos[gid][:2] = [sx * (hx - 0.04), sy * (hy - 0.04)]
        self.half = (hx, hy)
        if not self.randomize:
            self.servo = ServoBank()
            return
        s = rng.uniform(0.9, 1.15)                       # torso mass (battery/glue/wires vary)
        m.body_mass[self.torso_id] *= s
        m.body_inertia[self.torso_id] *= s
        m.geom_friction[:, 0] = nom["friction"][:, 0] * rng.uniform(0.7, 1.25)
        kp = nom["gain"] * rng.uniform(0.8, 1.2, 4)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_forcerange[:] = nom["force"] * rng.uniform(0.8, 1.1, (4, 1))
        self.servo = ServoBank()
        self.servo.randomize(rng)

    def _toe_to_edge(self, x, y, yaw):
        """Distance from the front of the feet to the desk boundary along the heading."""
        hx, hy = self.half
        c, s = math.cos(yaw), math.sin(yaw)
        tx, ty = x + TOE_X * c, y + TOE_X * s
        t = []
        if abs(c) > 1e-6:
            t.append(((hx if c > 0 else -hx) - tx) / c)
        if abs(s) > 1e-6:
            t.append(((hy if s > 0 else -hy) - ty) / s)
        return max(0.0, min(t))

    def _sense(self):
        d = self.data
        r, p, yaw = quat_rpy(d.qpos[3:7])
        tof = float(d.sensor("tof").data[0])
        if tof < 0:          # nothing within range: VL53L0X reports out-of-range
            tof = 2.0
        rng = self.np_random
        return dict(roll=r + rng.normal(0, 0.01), pitch=p + rng.normal(0, 0.01), yaw=yaw,
                    gyro=d.sensor("imu_gyro").data.copy() + rng.normal(0, 0.02, 3),
                    tof=tof * (1 + rng.normal(0, 0.03)) if tof < 1.2 else 2.0)

    def _obs(self, s):
        g = self.gait
        q = self.targets
        sole_h = [self.data.site_xpos[i][2] - bm.DESK_H for i in self.sole_sites]
        o = [s["roll"], s["pitch"], *(np.asarray(s["gyro"]) / 5.0), min(s["tof"], 0.5) / 0.5, float(g.edge),
             math.sin(g.phase), math.cos(g.phase), g.act, *(np.asarray(q) / 0.7),
             # proxy for "which foot is loaded", available on the robot from commanded ankle angles + IMU roll
             float(np.clip(s["roll"] * 5, -1, 1)), float(np.clip((max(sole_h) > 0.003) * 1.0, 0, 1)),
             self._heading_est(s) / math.pi, *self.prev_action]
        return np.asarray(o, dtype=np.float32)

    def _heading_est(self, s):
        """Heading change since reset as the robot would know it: integrated gyro z with a constant bias."""
        true = math.atan2(math.sin(s["yaw"] - self.yaw0), math.cos(s["yaw"] - self.yaw0))
        e = true + self.gyro_bias * self.t / self.control_hz
        return math.atan2(math.sin(e), math.cos(e))

    def _start_pose(self):
        rng = self.np_random
        hx, hy = self.half
        if self.task == "walk":
            return rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-math.pi, math.pi)
        if self.task == "patrol":
            return rng.uniform(-hx + 0.12, hx - 0.12), rng.uniform(-hy + 0.12, hy - 0.12), rng.uniform(-math.pi, math.pi)
        # edge: pick a side, a distance 18-40 cm toe-to-edge, heading within +-25 deg of the edge normal
        for _ in range(100):
            side = rng.integers(4)
            dist = rng.uniform(0.18, 0.40)
            yaw = [0.0, math.pi, math.pi / 2, -math.pi / 2][side] + rng.uniform(-0.45, 0.45)
            n = [(1, 0), (-1, 0), (0, 1), (0, -1)][side]
            lim = hx if n[0] else hy
            along = (hy if n[0] else hx) - 0.10
            c = (lim - dist - TOE_X) * (n[0] or n[1])
            other = rng.uniform(-along, along)
            x, y = (c, other) if n[0] else (other, c)
            if abs(x) < hx - 0.06 and abs(y) < hy - 0.06:
                return x, y, yaw
        return 0.0, 0.0, 0.0

    # ---------------- gym API ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._randomize_world()
        d = self.data
        mujoco.mj_resetData(self.model, d)
        x, y, yaw = (options or {}).get("pose") or self._start_pose()
        d.qpos[0:3] = [x, y, bm.DESK_H]
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(self.model, d)
        self.gait = GaitEngine(self.gait_base)
        self.servo.reset([0.0] * 4)
        d.ctrl[:] = self.servo.apply([0.0] * 4, 0.02)
        self.targets = [0.0] * 4
        for _ in range(300):                      # settle 0.3 s
            mujoco.mj_step(self.model, d)
        samples = [self._sense()["tof"] for _ in range(5)]
        self.gait.calibrate(samples)              # like the firmware at power-up
        lat = self.np_random.integers(self.latency_range[0], self.latency_range[1] + 1)
        self.queue = deque([np.zeros(self.action_space.shape)] * int(lat))
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.t, self.yaw0 = 0, yaw
        self.gyro_bias = math.radians(self.np_random.uniform(-0.5, 0.5))
        self.start_xy = np.array([x, y])
        self.stop_t, self.visited = 0.0, set()
        self.tipped = self.fell_off = False
        s = self._sense()
        return self._obs(s), self._info(s)

    def _apply_action(self, a):
        v, w = float(a[0]), float(a[1])
        if self.action_mode == "gait":
            b = self.gait_base
            self.gait.p["ankle_amp"] = b["ankle_amp"] * (1 + 0.4 * a[2])
            self.gait.p["hip_amp"] = b["hip_amp"] * (1 + 0.4 * a[3])
            self.gait.p["period"] = b["period"] * (1 + 0.4 * a[4])
        resid = np.asarray(a[2:6]) * 0.15 if self.action_mode == "joint" else np.zeros(4)
        return v, w, resid

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.queue.append(action)
        a = self.queue.popleft()                   # what reaches the robot after Wi-Fi delay
        v, w, resid = self._apply_action(a)
        d, dtg = self.data, 1.0 / self.gait_hz
        x0, y0 = d.qpos[0], d.qpos[1]
        ev0 = self.gait.edge_events
        for _ in range(self.gait_ticks):
            s = self._sense()
            q = self.gait.step(dtg, v, w, s["roll"], s["pitch"], s["tof"] if self.edge_reflex else None)
            if q is None:                          # fall reflex: limp, servos stop holding
                d.ctrl[:] = [d.qpos[i] for i in self.joint_qadr]
                for _ in range(1000):              # let it finish falling (1 s), then classify
                    d.ctrl[:] = [d.qpos[i] for i in self.joint_qadr]
                    mujoco.mj_step(self.model, d)
                if d.qpos[2] >= bm.DESK_H - 0.04:
                    self.tipped = True             # lying on the desk
                break
            else:
                self.targets = list(np.asarray(q) + resid)
                d.ctrl[:] = self.servo.apply(self.targets, dtg)
            for _ in range(self.sub):
                mujoco.mj_step(self.model, d)
        self.t += 1
        s = self._sense()
        self.fell_off = bool(d.qpos[2] < bm.DESK_H - 0.04)
        info = self._info(s)
        reward, done = self._reward(info, d.qpos[0] - x0, d.qpos[1] - y0, action, self.gait.edge_events - ev0)
        self.prev_action = action.astype(np.float32)
        obs = self._obs(s)
        terminated = bool(self.tipped or self.fell_off or done)
        truncated = self.t >= self.episode_len
        return obs, float(reward), terminated, truncated, info

    def _info(self, s):
        d = self.data
        x, y = float(d.qpos[0]), float(d.qpos[1])
        return dict(x=x, y=y, yaw=s["yaw"], toe_to_edge=self._toe_to_edge(x, y, s["yaw"]),
                    tipped=self.tipped, fell_off=getattr(self, "fell_off", False),
                    reflex_events=self.gait.edge_events, roll=s["roll"], stopped=getattr(self, "stop_t", 0) > 1.0)

    def _reward(self, info, dx, dy, a, new_reflex):
        dt = 1.0 / self.control_hz
        hx, hy = math.cos(self.yaw0), math.sin(self.yaw0)
        r = 0.0
        if self.task == "walk":
            fwd = (dx * hx + dy * hy) / dt                       # m/s along the start heading
            side = (-dx * hy + dy * hx) / dt
            herr = math.atan2(math.sin(info["yaw"] - self.yaw0), math.cos(info["yaw"] - self.yaw0))
            r = 30 * fwd - 15 * abs(side) - 0.05 * abs(herr) - 0.02 * abs(info["roll"])
            done = False
        elif self.task == "edge":
            yaw = info["yaw"]
            fwd = (dx * math.cos(yaw) + dy * math.sin(yaw)) / dt
            e = info["toe_to_edge"]
            r = 20 * fwd if e > STOP_BAND[1] else -20 * abs(fwd)  # approach, then stand still
            r -= 3.0 * new_reflex
            moving = abs(float(a[0])) > 0.1 or abs(float(a[1])) > 0.1
            self.stop_t = 0.0 if moving else self.stop_t + dt
            done = False
            if self.stop_t > 1.0 and e < 0.30:                   # committed stop near the edge
                lo, hi = STOP_BAND
                r += 10.0 if lo <= e <= hi else 10.0 * math.exp(-min(abs(e - lo), abs(e - hi)) / 0.03)
                done = True
        else:  # patrol
            cell = (int((info["x"] + 1) / 0.05), int((info["y"] + 1) / 0.05))
            r = 0.5 if cell not in self.visited else 0.0
            self.visited.add(cell)
            r -= 1.0 * new_reflex
            done = False
        if self.tipped:
            r -= 10.0
        if self.fell_off:
            r -= 20.0
        r -= 0.01 * float(np.sum((np.asarray(a) - self.prev_action) ** 2))   # smooth commands
        return r, done

    def render(self):
        if self.renderer is None:
            return None
        if not hasattr(self, "_vopt"):
            self._vopt = mujoco.MjvOption()
            self._vopt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0   # don't paint the ToF ray into camera frames
        self.renderer.update_scene(self.data, camera="eye", scene_option=self._vopt)
        return self.renderer.render()


if __name__ == "__main__":
    for task in ("walk", "edge", "patrol"):
        env = BipedEnv(task=task)
        obs, info = env.reset(seed=0)
        ret, n = 0.0, 0
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(np.array([1.0, 0.0] + [0.0] * (env.action_space.shape[0] - 2)))
            ret += r
            n += 1
            done = term or trunc
        print(f"{task:6s} full-forward: {n} steps, return {ret:7.2f}, tipped {info['tipped']}, fell off {info['fell_off']}, "
              f"reflex events {info['reflex_events']}, toe-to-edge {info['toe_to_edge'] * 100:.1f} cm, obs dim {obs.shape[0]}")
