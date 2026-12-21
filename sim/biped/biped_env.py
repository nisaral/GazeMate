"""Gymnasium env for the GazeMate v3.1 biped twin, in realistic worlds (worlds.py).

Timing, matching the real robot:
    physics 1 kHz  ->  gait engine + reflexes 50 Hz (on the ESP32)  ->  policy 10 Hz (laptop, over Wi-Fi)
    Wi-Fi latency 0-2 policy ticks, randomised per episode.

Worlds: desk, study_table, bed, steps, rough (see worlds.py; edit them to match your furniture).

Tasks
    walk    walk straight along the start heading. Reward: forward speed, minus sideways speed and heading error.
    edge    stop with the toes 7-12 cm before a big drop (before the distance-sensor reflex zone at ~6.5 cm).
    step    (steps world) a drop of 0.5-6 cm or a cliff ahead. Walk down drops up to STEP_SAFE; for bigger
            ones stop 2-12 cm before the edge, which raises the warning (the firmware's latched edge reflex).
    patrol  cover as much of the surface as possible: no falls, no tip-overs, few reflex triggers.
    goto    (study_table) walk to the red mug and stop within 8 cm of it, facing it (the body meets the mug at ~6 cm).
    dock    (arena) walk onto a 9 x 9 cm green pad and stop on it (centre within 3.5 cm).
    push    (arena) push a 4.5 cm, 20 g box onto the green pad (box centre within 5 cm); box off the desk = fail.
    follow  (arena) stay 8-25 cm from a slowly moving ball, facing it, for at least 60% of the episode.
    dodge   (arena) cross a 1 m desk to the green pad while a ball rolls across the path; touching it = fail.
    The arena tasks see objects through an on-chip colour-blob detector (see _blob): what an ESP32-CAM can run at
    QQVGA ~10 fps. Per object: u, v (-1..1), visible, size, and a short memory (last u, v, time since seen).

Action modes
    command  [v, w]                         walk speed and turn rate in [-1, 1] (what /walk?v=&w= sends)
    gait     [v, w, d_ankle, d_hip, d_T]    plus +-40% changes to the tuned tilt, swing and period
    joint    [v, w, 4 joint residuals]      plus +-0.15 rad per servo on top of the gait

Observation (float32, 17 + action dims, + 4 with detector=True):
    roll, pitch, gyro x/y/z, tof (m, /0.5), edge-reflex flag, gait phase sin/cos, gait activity,
    4 servo targets, stance-side proxy, foot-in-air flag, heading change since reset (integrated gyro with
    an MPU6050-like bias), last action, [detector: u, v, visible, area of the red blob in the camera]
Images: render() returns the 'eye' camera (OV2640 view). camera_fx=True adds what the real MJPEG stream
does: JPEG compression, sensor noise, exposure and white-balance jitter, slight blur.

Privileged info (rewards, evaluation, the web viewer; never in obs):
    x, y, z, yaw, toe_to_edge (big drop), drop_ahead / drop_h (first drop of any size), rise_ahead,
    tipped, fell_off, reflex_events, warning, stopped, target_dist, outcome
"""
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model as bm  # noqa: E402
import worlds as W  # noqa: E402
from balltrack import BallTrack  # noqa: E402
from gait import GAIT_DEFAULTS, GaitEngine  # noqa: E402
from servo import ServoBank  # noqa: E402

GAIT_FILE = Path(__file__).with_name("gait_params.json")
TOE_X = 0.030          # front of the feet, ahead of the hips
REFLEX_ZONE = 0.065    # toe-to-edge distance at which the 45 deg beam crosses the edge
STOP_BAND = (0.07, 0.12)
WARN_BAND = (0.02, 0.12)
STEP_SAFE = 0.005      # biggest drop the scripted gait walks down reliably: 0.5 cm 5/6, 1 cm and up 0/6 (check_twin.py --steps)
WORLD_GROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
DEFAULT_WORLD = dict(walk="desk", edge="desk", patrol="desk", step="steps", goto="study_table",
                     dock="arena", push="arena", follow="arena", dodge="arena",
                     patrol_dock="arena", seek_box="arena", seek_ball="arena", line="arena")
# Task arena. The first four are the original tasks (4-slot task input, brains with 59 inputs); a brain trained with
# arena8 (any of the last four tasks, or world_params arena8=True) has an 8-slot task input and runs all eight.
ARENA = ("dock", "push", "follow", "dodge", "patrol_dock", "seek_box", "seek_ball", "line")
ARENA4, ARENA_NEW = ARENA[:4], ARENA[4:]
BLOBS = dict(dock=("pad", None), push=("box0", "pad"), follow=("ball", None), dodge=("pad", "ball"),
             patrol_dock=("pad", None), seek_box=("box0", "ball"), seek_ball=("ball", "box0"), line=("line", None))
BLOB_R = dict(pad=0.045, box0=0.0225, ball=0.025, line=0.01)
PATROL_S = 25.0        # patrol_dock: explore this long, then the task input switches to "dock" (the "go home" command)
BLOB_MEM_S = 15.0   # seconds the 'time since seen' memory counts to: long enough to dead-reckon the last ~17 cm blind approach
CAM_HFOV = 2 * math.atan(math.tan(math.radians(41.0) / 2) * 4 / 3)


# Optional 160 deg (diagonal) OV2640 lens, about 128 x 96 deg on the 4:3 image, modelled as an equidistant fisheye.
# Select it with BipedEnv(lens="wide") or GAZEMATE_LENS=wide (so spawned training workers use it too).
WIDE_H, WIDE_V, CAM_TILT = math.radians(64), math.radians(48), math.radians(25)
WIDE_U_MAX = 1.4       # u is a true floor bearing / WIDE_H, so blobs low in the corners go a little past 1
WIDE_MIN_SIZE = 0.046  # the firmware needs 6 samples of a blob (every 2nd pixel): radius ~2.8 px of 60


def lens_name():
    return os.environ.get("GAZEMATE_LENS", "normal")


def wide_u(x, y):
    """Fisheye image angles x (right), y (up) in rad -> floor bearing / WIDE_H with the camera tilt removed. The
    firmware computes the same in lens.h (lensU)."""
    t = math.hypot(x, y) + 1e-9
    k = math.sin(t) / t
    az = math.atan2(k * x, math.cos(t) * math.cos(CAM_TILT) + k * y * math.sin(CAM_TILT))
    return max(-WIDE_U_MAX, min(WIDE_U_MAX, az / WIDE_H))


def wide_project(v):
    """Points in the camera frame (x right, y up, -z forward) -> equidistant fisheye image angles x, y in rad."""
    r = np.hypot(v[..., 0], v[..., 1]) + 1e-9
    th = np.arctan2(r, -v[..., 2])
    return th * v[..., 0] / r, th * v[..., 1] / r


def mem_u(u_seen, turned, wide=False):
    """Where a blob last seen at image position u_seen should be now, after the robot turned `turned` rad (gyro),
    in the same u units (+ = right; beyond +-1 means outside the view). The firmware computes exactly this."""
    if wide:
        b = u_seen * WIDE_H + turned
        return math.atan2(math.sin(b), math.cos(b)) / WIDE_H
    th = math.tan(CAM_HFOV / 2)
    b = math.atan(u_seen * th) + turned                 # bearing to the right of the camera axis
    b = max(-1.4, min(1.4, math.atan2(math.sin(b), math.cos(b))))
    return max(-4.0, min(4.0, math.tan(b) / th))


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
    # Reflex threshold: walking rocks the body and moves the reading by up to ~1.5 cm, so 2 cm is the smallest jump that
    # never false-triggers. That catches drops >= ~1.4 cm; 0.5-1.4 cm drops are a blind band for the beam alone.
    p["tof_jump"] = 0.020
    return p


class BipedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, task="walk", world=None, action_mode="command", control_hz=10, gait_hz=50, randomize=True,
                 edge_reflex=True, latency_steps=(0, 2), render_mode=None, render_size=(120, 160), camera_fx=True,
                 detector=False, episode_s=None, model_params=None, gait_params=None, world_params=None,
                 obs_mode="full", tof_grid=False, cam_edge=False, v_cmd=1.0, perturb=None, robot="biped", calib=None,
                 lens=None, ball_track=None):
        """obs_mode "mcu": only signals the ESP32 itself has (no foot-contact flag), and no Wi-Fi delay, because the
        policy runs on the chip. action_mode "residual": [speed, turn, tilt, period] corrections on top of the tuned
        gait; zero output = the plain gait walking at v_cmd. tof_grid: add a VL53L5CX 8x8 zone grid (16 pooled zones).
        cam_edge: add 4-column visual desk-edge distances from the OV2640 camera (zero extra hardware).
        ball_track: add the ball's position and velocity on the desk (balltrack.py), or set GAZEMATE_BALL=1."""
        assert task in ("walk", "edge", "step", "patrol", "goto") + ARENA and action_mode in ("command", "gait", "joint", "residual")
        assert obs_mode in ("full", "mcu")
        self.obs_mode, self.tof_grid, self.cam_edge, self.v_cmd = obs_mode, tof_grid, cam_edge, v_cmd
        # perturb (benchmark v2): weak=servo strength factor (e.g. 0.7), push=(min N, max N) side shoves every 2-4 s,
        # tof_fault=probability a distance reading / grid zone drops out, desk_rand=True for a new desk size every episode
        self.perturb = dict(perturb or {})
        lens = lens or lens_name()
        assert lens in ("normal", "wide")
        self.lens, self.wide, self._lens_k = lens, lens == "wide", 1.0   # _lens_k: this episode's lens scale error
        self.ball_track = bool(int(os.environ.get("GAZEMATE_BALL", "0"))) if ball_track is None else bool(ball_track)
        self.ball_track = self.ball_track and task in ARENA
        self.track, self._size_k = BallTrack(), 1.0
        # calib: a fitted twin (sim/biped/twin_fit.py) -> randomise narrowly around YOUR robot instead of a generic SG90
        # build. Keys: servo_speed_rad_s, backlash_deg, kp_scale, torque_scale, mass_scale, friction_scale.
        if calib is None and os.environ.get("GAZEMATE_CALIB"):
            calib = json.loads(Path(os.environ["GAZEMATE_CALIB"]).read_text())
        self.calib = calib
        if obs_mode == "mcu" and latency_steps == (0, 2):
            latency_steps = (0, 0)
        self.task, self.action_mode, self.randomize, self.edge_reflex = task, action_mode, randomize, edge_reflex
        self.world = world or DEFAULT_WORLD[task]
        self.world_params = dict(world_params or {})
        if task in ARENA:
            self.world_params.setdefault("task", task)
        self.arena8 = task in ARENA_NEW or bool(self.world_params.get("arena8"))
        if task == "walk" and self.world == "desk":
            self.world_params.setdefault("desk_x", 1.6)
            self.world_params.setdefault("desk_y", 1.6)
        self.latency_range = latency_steps
        self.model_params = dict(model_params or {})
        assert robot in ("biped", "biped_plus")
        self.robot = robot
        self.nj = 6 if robot == "biped_plus" else 4
        if robot == "biped_plus":
            self.model_params["knees"] = True
        if tof_grid:
            self.model_params["tof_grid"] = True
        self.gait_hz, self.control_hz = gait_hz, control_hz
        self.gait_ticks = gait_hz // control_hz
        self.episode_len = int((episode_s or {"walk": 15, "edge": 25, "step": 25, "patrol": 60, "goto": 45, "dock": 45, "push": 60, "follow": 40, "dodge": 40,
                                   "patrol_dock": 70, "seek_box": 40, "seek_ball": 40, "line": 50}[task]) * control_hz)
        self.gait_base = dict(gait_params or tuned_gait())
        if robot == "biped_plus":
            self.gait_base["knees"] = True
            plus = GAIT_FILE.with_name("gait_plus.json")
            if gait_params is None and plus.exists():         # tuned by tune_plus.py
                self.gait_base.update({k: v for k, v in json.loads(plus.read_text()).items() if k in GAIT_DEFAULTS})
        self.render_mode, self.render_size, self.camera_fx, self.detector = render_mode, render_size, camera_fx, detector
        self.renderer = None
        self._det = None
        self.recorder = None          # callable(env) called at every gait tick (50 Hz); used by benchmark.py
        na = {"command": 2, "gait": 5, "joint": 6, "residual": 4}[action_mode]
        self.action_space = gym.spaces.Box(-1, 1, (na,), np.float32)
        nobs = (17 if obs_mode == "full" else 16 + 5) + na + (4 if detector else 0) + (16 if tof_grid else 0) + (4 if cam_edge else 0) + (4 if self.ball_track else 0) + ((22 if self.arena8 else 18) if task in ARENA else 0) + (self.nj - 4)
        self.observation_space = gym.spaces.Box(-5, 5, (nobs,), np.float32)
        self._build(np.random.default_rng(0))

    # ---------------- model / world ----------------
    def _build(self, rng):
        self.wspec = W.build(self.world, rng, self.world_params)
        self.xml = bm.build_xml(self.model_params, self.wspec)       # kept for the in-browser live sim exporter
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.sub = int(round(1 / self.gait_hz / m.opt.timestep))
        self.nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), friction=m.geom_friction.copy(),
                        gain=m.actuator_gainprm[:, 0].copy(), force=m.actuator_forcerange.copy())
        self.torso_id = m.body("torso").id
        self.sole_sites = [m.site("sole_L").id, m.site("sole_R").id]
        self.sole_geoms = {m.geom("sole_L").id, m.geom("sole_R").id}
        self.joint_qadr = [m.joint(n).qposadr[0] for n in ("hip_L", "hip_R", "ankle_L", "ankle_R", "knee_L", "knee_R")[:self.nj]]
        if self.tof_grid:
            self.grid_adr = np.array([m.sensor_adr[m.sensor(f"tg{r}{c}").id] for r in range(8) for c in range(8)])
        self.robot_geoms = set(np.where(m.geom_group == 1)[0].tolist())
        self.cam_id = m.camera("eye").id
        self.box_qadr = m.jnt_qposadr[m.joint("box_free").id] if "box0" in self.wspec.get("objects", {}) else None
        self.ball_mid = int(m.body_mocapid[m.body("ball").id]) if self.wspec.get("ball") else None
        if self.render_mode or self.detector:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = mujoco.Renderer(m, *self.render_size)
            self._vopt = mujoco.MjvOption()
            self._vopt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    def _randomize_physics(self):
        m, rng, nom = self.model, self.np_random, self.nom
        self.servo = ServoBank(self.nj)
        if not self.randomize:
            return
        c = self.calib
        if c:                                            # fitted to a real robot: +-5 % around its measured values
            j = lambda k: c.get(k, 1.0) * rng.uniform(0.95, 1.05)
            s = j("mass_scale")
            m.body_mass[self.torso_id] = nom["mass"][self.torso_id] * s
            m.body_inertia[self.torso_id] = nom["inertia"][self.torso_id] * s
            m.geom_friction[:, 0] = nom["friction"][:, 0] * j("friction_scale")
            kp = nom["gain"] * np.array([j("kp_scale") for _ in range(self.nj)])
            m.actuator_gainprm[:, 0] = kp
            m.actuator_biasprm[:, 1] = -kp
            m.actuator_forcerange[:] = nom["force"] * np.array([[j("torque_scale")] for _ in range(self.nj)])
            sp, bl = c.get("servo_speed_rad_s", 10.0), c.get("backlash_deg", 2.0)
            self.servo.randomize(rng, backlash_deg=(0.8 * bl, 1.2 * bl), speed=(0.95 * sp, 1.05 * sp))
        else:
            s = rng.uniform(0.9, 1.15)                   # torso mass (glue, wires, battery vary)
            m.body_mass[self.torso_id] = nom["mass"][self.torso_id] * s
            m.body_inertia[self.torso_id] = nom["inertia"][self.torso_id] * s
            m.geom_friction[:, 0] = nom["friction"][:, 0] * rng.uniform(0.8, 1.2)
            kp = nom["gain"] * rng.uniform(0.8, 1.2, self.nj)
            m.actuator_gainprm[:, 0] = kp
            m.actuator_biasprm[:, 1] = -kp
            m.actuator_forcerange[:] = nom["force"] * rng.uniform(0.8, 1.1, (self.nj, 1))
            self.servo.randomize(rng)
        wk = self.perturb.get("weak")
        if wk:                                           # tired battery / worn servos: less torque and stiffness
            m.actuator_forcerange[:] *= wk
            m.actuator_gainprm[:, 0] *= (1 + wk) / 2
            m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]

    @classmethod
    def from_params(cls, path, **kw):
        """Match the twin to a calibrated real robot. Known keys: servo_speed_rad_s, backlash_deg, kp,
        torque_nm, mass_g, latency_s, gait (dict). Surface friction belongs in worlds.MAT."""
        p = json.loads(Path(path).read_text())
        mp = kw.pop("model_params", {})
        for k_in, k_out in (("kp", "kp"), ("torque_nm", "torque")):
            if p.get(k_in) is not None:
                mp[k_out] = p[k_in]
        if p.get("mass_g"):
            mp["torso_mass"] = p["mass_g"] / 1000 - 2 * 0.018
        if p.get("latency_s") is not None:
            lat = int(round(p["latency_s"] * kw.get("control_hz", 10)))
            kw.setdefault("latency_steps", (max(0, lat - 1), lat + 1))
        if p.get("gait"):
            kw["gait_params"] = dict(tuned_gait(), **p["gait"])
        env = cls(model_params=mp, **kw)
        env._calib = p
        return env

    # ---------------- ground truth from the geometry (mj_ray on world geoms only) ----------------
    def ground_z(self, x, y, z_from=None):
        z0 = 2.0 if z_from is None else z_from
        gid = np.zeros(1, dtype=np.int32)
        d = mujoco.mj_ray(self.model, self.data, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]), WORLD_GROUP, 1, -1, gid)
        return z0 - d if d >= 0 else -1.0

    def _support(self):
        """Height of what the feet stand on (max of rays under the 4 sole corners)."""
        zs = []
        for sid in self.sole_sites:
            p = self.data.site_xpos[sid]
            zs.append(self.ground_z(p[0], p[1], p[2] + 0.03))
        return max(zs)

    def _profile(self, x, y, yaw, sup):
        """March ahead of the toes: first drop (>4 mm), its height, first big drop (>STEP_SAFE), first rise (>6 mm)."""
        c, s = math.cos(yaw), math.sin(yaw)
        drop = big = rise = None
        drop_h = 0.0
        for k in range(1, 121):
            dist = k * 0.005
            px, py = x + (TOE_X + dist) * c, y + (TOE_X + dist) * s
            g = self.ground_z(px, py, sup + 0.15)
            hgt = sup - g if g > -0.5 else 9.0
            if rise is None and hgt < -0.006:
                rise = dist
            if drop is None and hgt > 0.004:
                drop, drop_h = dist, hgt
            if big is None and hgt > STEP_SAFE + 0.004:
                big = dist
            if rise is not None and big is not None:
                break
        return drop, drop_h, big, rise

    # ---------------- sensing ----------------
    def _sense(self):
        d = self.data
        r, p, yaw = quat_rpy(d.qpos[3:7])
        tof = float(d.sensor("tof").data[0])
        if tof < 0:
            tof = 2.0
        rng = self.np_random
        out = dict(roll=r + rng.normal(0, 0.01), pitch=p + rng.normal(0, 0.01), yaw=yaw,
                   gyro=d.sensor("imu_gyro").data.copy() + rng.normal(0, 0.02, 3),
                   tof=tof * (1 + rng.normal(0, 0.03)) if tof < 1.2 else 2.0)
        pf = self.perturb.get("tof_fault", 0.0)
        if pf and rng.random() < pf:                      # dropout: no return, reads like a drop
            out["tof"] = 2.0
        if self.tof_grid:
            g = d.sensordata[self.grid_adr]
            g = np.where((g < 0) | (g > 1.2), 2.0, g * (1 + rng.normal(0, 0.03, g.shape)))
            if pf:
                g = np.where(rng.random(g.shape) < pf, 2.0, g)
            out["grid"] = g.reshape(8, 8)
        return out

    def _foot_in_air(self):
        touching = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for g in (c.geom1, c.geom2):
                if g in self.sole_geoms:
                    touching.add(g)
        return 1.0 if len(touching) < 2 else 0.0

    def _heading_est(self, s):
        true = math.atan2(math.sin(s["yaw"] - self.yaw0), math.cos(s["yaw"] - self.yaw0))
        e = true + self.gyro_bias * self.t / self.control_hz
        return math.atan2(math.sin(e), math.cos(e))

    def detect(self):
        if self._det is None:
            sys.path.insert(0, str(Path(__file__).parents[2] / "perception"))
            from color_detector import ColorDetector
            self._det = ColorDetector()
        import cv2
        u, v, vis, area = self._det(cv2.cvtColor(self._frame(), cv2.COLOR_RGB2BGR))
        return [u, v, vis, min(area * 20, 1.0)]

    def obj_pos(self, name):
        if name == "box0":
            return self.data.qpos[self.box_qadr:self.box_qadr + 3].copy()
        if name == "ball":
            return self.data.mocap_pos[self.ball_mid].copy()
        if name == "line":                                 # the nearest tape point ahead that the camera can actually see
            return self._line_seen()
        x, y, z = self.wspec["objects"][name]
        return np.array([x, y, z + 0.001])

    def _blob(self, name):
        """Colour-blob detector on the camera image, computed geometrically (fast, headless): project the object into the
        OV2640 view, check the line of sight with a ray, add pixel noise and misses. Returns u (+ = right), v (+ = up),
        visible, apparent size (radius / half the vertical view)."""
        d, rng = self.data, self.np_random
        p = self.obj_pos(name)
        c, R_ = d.cam_xpos[self.cam_id], d.cam_xmat[self.cam_id].reshape(3, 3)
        v = R_.T @ (p - c)
        if self.wide:
            return self._blob_wide(name, p, c, v)
        fwd = -v[2]
        if fwd < 0.02:
            return [0.0, 0.0, 0.0, 0.0]
        tv, th = math.tan(math.radians(41.0) / 2), math.tan(CAM_HFOV / 2)
        u, vv = v[0] / fwd / th, v[1] / fwd / tv
        size = BLOB_R[name] / fwd / tv
        dim = self.perturb.get("dim", 0.0)                 # dim light: more missed frames, noisier blobs, small ones vanish
        if abs(u) > 1 or abs(vv) > 1 or size < 0.03 + 0.04 * dim or rng.random() < 0.05 + 0.25 * dim:
            return [0.0, 0.0, 0.0, 0.0]
        if self._hidden(name, p, c):
            return [0.0, 0.0, 0.0, 0.0]
        n = rng.normal(0, 0.02 + 0.04 * self.perturb.get("dim", 0.0), 2)
        return [float(np.clip(u + n[0], -1, 1)), float(np.clip(vv + n[1], -1, 1)), 1.0, float(min(size, 1.0))]

    def _hidden(self, name, p, c):
        """Is something else between the camera and the object?"""
        dist = float(np.linalg.norm(p - c))
        gid = np.zeros(1, dtype=np.int32)
        hit = mujoco.mj_ray(self.model, self.data, c, (p - c) / dist, None, 1, self.torso_id, gid)
        tgt_g = "box" if name == "box0" else name
        return 0 <= hit < dist - BLOB_R[name] - 0.01 and self.model.geom(int(gid[0])).name != tgt_g

    def _blob_wide(self, name, p, c, v):
        """_blob for the 160 deg lens: sees much further to the sides and down, but everything looks smaller."""
        rng, dim = self.np_random, self.perturb.get("dim", 0.0)
        x, y = (float(q) * self._lens_k for q in wide_project(v))
        size = BLOB_R[name] / float(np.linalg.norm(p - c)) / WIDE_V * self._lens_k
        if abs(x) > WIDE_H or abs(y) > WIDE_V or size < WIDE_MIN_SIZE + 0.04 * dim or rng.random() < 0.05 + 0.25 * dim:
            return [0.0, 0.0, 0.0, 0.0]
        if self._hidden(name, p, c):
            return [0.0, 0.0, 0.0, 0.0]
        n = rng.normal(0, 0.02 + 0.04 * dim, 2)
        x, y = x + n[0] * WIDE_H, y + n[1] * WIDE_V
        return [wide_u(x, y), float(np.clip(y / WIDE_V, -1, 1)), 1.0, float(min(size, 1.0))]

    def _arena_obs(self):
        shown = "dock" if (self.task == "patrol_dock" and self.returning) else self.task   # "go home" switches the input
        o = [1.0 if shown == t else 0.0 for t in (ARENA if self.arena8 else ARENA4)]
        for k, name in enumerate(BLOBS[self.task]):
            if name is None:
                o += [0.0] * 7
                continue
            b = self._blob(name)
            mem = self.blob_mem[k]                          # [u, v, seconds since seen, u when seen, heading when seen]
            hdg = getattr(self, "_hdg", 0.0)
            if b[2] > 0:
                mem[:] = [b[0], b[1], 0.0, b[0], hdg]
            else:
                mem[2] = min(mem[2] + 1.0 / self.control_hz, BLOB_MEM_S)
                if mem[2] < BLOB_MEM_S:                     # dead-reckon: turn the remembered bearing with the gyro
                    mem[0] = mem_u(mem[3], hdg - mem[4], self.wide)
            o += b + [mem[0], mem[1], mem[2] / BLOB_MEM_S]
        return o

    def _ball_obs(self, slots):
        """Ball position and velocity on the desk. The distance comes from the blob's size, which on the real camera is a
        count of a few pixels, so it gets 8% noise per frame and an 8% error that lasts the whole episode."""
        k = BLOBS[self.task].index("ball") if "ball" in BLOBS[self.task] else None
        b = slots[7 * k: 7 * k + 4] if k is not None else [0.0] * 4
        u, vis, size = b[0], b[2] > 0.5, b[3]
        if vis:
            size *= self._size_k * (1 + float(self.np_random.normal(0, 0.08)))
        tv = math.tan(math.radians(41.0) / 2)
        bearing = u * WIDE_H if self.wide else math.atan(u * math.tan(CAM_HFOV / 2))
        return self.track.step(bearing, vis, size, self._hdg, self.gait.v * self.gait.act, WIDE_V if self.wide else tv)

    def _cam_edge(self, s):
        """4-column visual desk-edge distance strip (0..0.60 m normalized to 0..1) from the OV2640 camera view.
        Matches BlobCam::edgeCol in camblob.h without calling the OpenGL renderer."""
        d, rng = self.data, self.np_random
        x, y, yaw = float(d.qpos[0]), float(d.qpos[1]), s["yaw"]
        sup = self._support()
        dim = self.perturb.get("dim", 0.0)
        out = []
        for az in (-0.34, -0.11, 0.11, 0.34):
            ang = yaw + az
            ca, sa = math.cos(ang), math.sin(ang)
            dist = 0.60
            for k in range(3, 31):
                r = k * 0.02
                g = self.ground_z(x + (TOE_X + r) * ca, y + (TOE_X + r) * sa, sup + 0.15)
                if g < -0.5 or sup - g > 0.010 or sup - g < -0.025:
                    dist = r
                    break
            if rng.random() < 0.04 + 0.15 * dim:
                dist = 0.60
            else:
                dist = max(0.0, min(0.60, dist + float(rng.normal(0, 0.02 + 0.03 * dim))))
            out.append(dist / 0.60)
        return out

    def _obs(self, s):
        g = self.gait
        o = [s["roll"], s["pitch"], *(np.asarray(s["gyro"]) / 5.0), min(s["tof"], 0.5) / 0.5, float(g.edge),
             math.sin(g.phase), math.cos(g.phase), g.act, *(np.asarray(self.targets) / 0.7),
             float(np.clip(s["roll"] * 5, -1, 1))]
        if self.obs_mode == "full":
            o.append(self._foot_in_air())                  # privileged: the real robot has no foot switches
        else:                                              # the chip knows which mode it was told to run
            o += [1.0 if self.task == t else 0.0 for t in ("walk", "edge", "step", "patrol", "goto")]
        self._hdg = self._heading_est(s)
        o += [self._hdg / math.pi, *self.prev_action]
        if self.detector:
            o += self.detect()
        if self.tof_grid:                                  # 4x4 min-pooled zones, relative to the calibrated desk
            rel = np.clip((s["grid"] - self.grid0) / 0.1, -1.0, 3.0)
            o += rel.reshape(4, 2, 4, 2).min(axis=(1, 3)).ravel().tolist()
        if self.cam_edge:
            o += self._cam_edge(s)
        if self.task in ARENA:
            arena = self._arena_obs()
            if self.ball_track:
                o += self._ball_obs(arena[-14:])
            o += arena
        return np.asarray(o, dtype=np.float32)

    # ---------------- spawn ----------------
    def _spawn(self, options):
        rng = self.np_random
        sp = self.wspec["spawn"]
        reg = sp.get(self.task, sp["*"])
        if isinstance(reg, list):                          # steps world: one region per lane
            lane = (options or {}).get("lane")
            reg = reg[int(rng.integers(len(reg))) if lane is None else lane]
            self.lane = reg["lane"]
        else:
            self.lane = None
        if self.task == "edge" and self.world == "desk":   # face an edge 18-40 cm away, heading +-25 deg
            hx, hy = self.world_params.get("desk_x", 0.72) / 2, self.world_params.get("desk_y", 0.44) / 2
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
        return rng.uniform(*reg["x"]), rng.uniform(*reg["y"]), rng.uniform(*reg["yaw"])

    # ---------------- gym API ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.perturb.get("desk_rand"):                  # an unseen desk size every episode
            self.world_params["desk_x"] = float(self.np_random.uniform(0.5, 1.2))
            self.world_params["desk_y"] = float(self.np_random.uniform(0.35, 0.8))
        self._build(self.np_random)                        # new layout every episode (object jitter, bumps, folds)
        self._randomize_physics()
        d = self.data
        mujoco.mj_resetData(self.model, d)
        mujoco.mj_forward(self.model, d)
        self.lane = None
        if self.wide and self.randomize:                   # cheap wide lenses differ: the true view is up to 6% off nominal
            self._lens_k = float(self.np_random.uniform(0.94, 1.06))
        for _ in range(200):                               # reject spawns on uneven ground or next to obstacles
            x, y, yaw = (options or {}).get("pose") or self.wspec.get("pose") or self._spawn(options)
            c, s = math.cos(yaw), math.sin(yaw)
            zs = [self.ground_z(x + fx * c - fy * s, y + fx * s + fy * c) for fx in (-0.026, 0.03) for fy in (-0.042, 0.042)]
            ring = [self.ground_z(x + 0.09 * math.cos(a), y + 0.09 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
            if (options or {}).get("pose") or self.wspec.get("pose") or (max(zs) - min(zs) < 0.003 and max(ring) - min(zs) < 0.004):
                break
        # Set the robot down flat on the surface, as a person would on a tilted board: fit a plane to the four
        # foot corners and tilt the body to it. On flat ground this is the old upright, yaw-only pose.
        gx = ((zs[2] + zs[3]) - (zs[0] + zs[1])) / (2 * 0.056)   # rise per metre along the heading
        gy = ((zs[1] + zs[3]) - (zs[0] + zs[2])) / (2 * 0.084)   # rise per metre to the left
        if max(abs(gx), abs(gy)) > 0.6:                           # a step edge, not a slope: stay upright
            gx = gy = 0.0
        pa, ra = -math.atan(gx), math.atan(gy)
        qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        qp = np.array([math.cos(pa / 2), 0, math.sin(pa / 2), 0])
        qr = np.array([math.cos(ra / 2), math.sin(ra / 2), 0, 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qy, qp)
        mujoco.mju_mulQuat(quat, quat.copy(), qr)
        d.qpos[0:3] = [x, y, (max(zs) if gx == gy == 0.0 else sum(zs) / 4) + 0.001]
        d.qpos[3:7] = quat
        mujoco.mj_forward(self.model, d)
        self.gait = GaitEngine(self.gait_base)
        knee0 = self.gait_base.get("knee_crouch", 0.0)
        if self.nj > 4:                                    # firmware reads the IMU at power-up and leans the knees
            pitch0 = self._sense()["pitch"]
            self.gait.pitch_f = pitch0
            knee0 += max(-0.35, min(0.35, self.gait_base.get("knee_lean", 0.0) * pitch0))
        q0 = [0.0] * 4 + [knee0] * (self.nj - 4)
        self.servo.reset(q0)
        d.ctrl[:] = self.servo.apply(q0, 0.02)
        self.targets = list(q0)
        for _ in range(400):                               # settle 0.4 s (soft surfaces sink in)
            mujoco.mj_step(self.model, d)
        self.gait.calibrate([self._sense()["tof"] for _ in range(5)])   # like the firmware at power-up
        if self.tof_grid:
            self.grid0 = np.median([self._sense()["grid"] for _ in range(5)], axis=0)
        lat = self.np_random.integers(self.latency_range[0], self.latency_range[1] + 1)
        self.queue = deque([np.zeros(self.action_space.shape)] * int(lat))
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.t, self.yaw0 = 0, yaw
        self.gyro_bias = math.radians(self.np_random.uniform(-0.5, 0.5))
        self.z0 = float(d.qpos[2])
        self.sup0 = self._support()
        self.stop_t, self.visited = 0.0, set()
        self.next_push = self.np_random.uniform(2, 4) * self.control_hz
        self.tipped = self.fell_off = False
        self.outcome = None
        self.target = self.wspec.get("target")
        self.blob_mem = [[0.0, 0.0, BLOB_MEM_S, 0.0, 0.0], [0.0, 0.0, BLOB_MEM_S, 0.0, 0.0]]
        self.track.reset()
        if self.ball_track:
            self._size_k = float(np.clip(1 + self.np_random.normal(0, 0.08), 0.8, 1.2))
        self.good_t, self.ball_t, self.ball_wp, self.ball_vel = 0, 0.0, 1, np.zeros(3)
        self.returning, self.line_bad_t, self.line_dev = False, 0.0, []
        self.line_pts = np.asarray(self.wspec["line"], float) if self.wspec.get("line") else None
        if self.ball_mid is not None:
            self._ball_init()
        self.obj0 = {k: self.obj_pos(k).copy() for k in list(self.wspec.get("objects", {})) + (["ball"] if self.ball_mid is not None else [])}
        self.step_h = None
        if self.lane is not None:
            self.step_h = self.wspec["lanes"][self.lane][1]
        s = self._sense()
        self.last_info = self._info(s)
        self.prev_target_dist = self.last_info["target_dist"]
        self.prev_arena = self._arena_dists(self.last_info) if self.task in ARENA else None
        return self._obs(s), self.last_info

    def _ball_init(self):
        bs, top = self.wspec["ball"], self.wspec["top"]
        if bs["mode"] == "loop":
            self.data.mocap_pos[self.ball_mid] = [*bs["path"][0], top + 0.025]
        elif bs["mode"] == "static":
            self.data.mocap_pos[self.ball_mid] = [*bs["pos"], top + 0.025]
        else:
            self.ball_next = self.np_random.uniform(0.5, 3.0)
            self.data.mocap_pos[self.ball_mid] = [0.0, bs["y_half"] + 0.3, top + 0.025]   # parked off the desk

    def _ball_tick(self, dt):
        """Scripted ball: loops through waypoints (follow) or rolls straight across the desk every few seconds (dodge)."""
        bs, d = self.wspec["ball"], self.data
        if bs["mode"] == "static":
            return
        p = d.mocap_pos[self.ball_mid].copy()
        self.ball_t += dt
        if bs["mode"] == "loop":
            tgt = np.array([*bs["path"][self.ball_wp % len(bs["path"])], p[2]])
            e = tgt - p
            n = np.linalg.norm(e)
            if n < 0.01:
                self.ball_wp += 1
            self.ball_vel = e / max(n, 1e-9) * bs["speed"] * (0.5 + 0.5 * math.sin(0.4 * self.ball_t) ** 2)   # it slows and speeds up
        else:
            if abs(p[1]) > bs["y_half"] + 0.05 or not self.ball_vel.any():
                self.ball_vel = np.zeros(3)
                if self.ball_t >= self.ball_next:                   # launch a new roll from one side
                    side = 1.0 if self.np_random.random() < 0.5 else -1.0
                    p[:2] = [self.np_random.uniform(*bs["x_rng"]), side * bs["y_half"]]
                    self.ball_vel = np.array([self.np_random.uniform(-0.01, 0.01), -side * bs["speed"], 0.0])
                    self.ball_next = self.ball_t + self.np_random.uniform(*bs["gap"])
        d.mocap_pos[self.ball_mid] = p + self.ball_vel * dt

    def _apply_action(self, a):
        if self.action_mode == "residual":
            b = self.gait_base
            v = self.v_cmd * float(np.clip(1.0 + a[0], 0.0, 1.0))   # a0 >= 0: full commanded speed; -1: stop
            w = 0.6 * float(a[1])
            self.gait.p["ankle_amp"] = b["ankle_amp"] * (1 + 0.3 * a[2])
            self.gait.p["period"] = b["period"] * (1 + 0.3 * a[3])
            return v, w, np.zeros(4)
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
        a = self.queue.popleft()                           # what reaches the robot after Wi-Fi delay
        v, w, resid = self._apply_action(a)
        d, dtg = self.data, 1.0 / self.gait_hz
        x0, y0 = d.qpos[0], d.qpos[1]
        ev0 = self.gait.edge_events
        push = self.perturb.get("push")
        if push and self.t >= self.next_push:              # a side shove lasting one control step (0.1 s)
            ang = self.np_random.uniform(0, 2 * math.pi)
            f = self.np_random.uniform(*push)
            d.xfrc_applied[self.torso_id, :2] = [f * math.cos(ang), f * math.sin(ang)]
            self.next_push = self.t + self.np_random.uniform(2, 4) * self.control_hz
        for _ in range(self.gait_ticks):
            if self.ball_mid is not None:
                self._ball_tick(dtg)
            s = self._sense()
            q = self.gait.step(dtg, v, w, s["roll"], s["pitch"], s["tof"] if self.edge_reflex else None)
            if q is None:                                  # fall reflex: limp; let it finish falling, then classify
                for k in range(1000):
                    d.ctrl[:] = [d.qpos[i] for i in self.joint_qadr]
                    mujoco.mj_step(self.model, d)
                    if self.recorder and k % 20 == 19:
                        self.recorder(self)
                if d.qpos[2] >= self.z0 - 0.10:
                    self.tipped = True
                break
            self.targets = list(np.asarray(q) + np.r_[resid, np.zeros(self.nj - 4)])
            d.ctrl[:] = self.servo.apply(self.targets, dtg)
            for _ in range(self.sub):
                mujoco.mj_step(self.model, d)
            if self.recorder:
                self.recorder(self)
        d.xfrc_applied[self.torso_id, :] = 0
        self.t += 1
        s = self._sense()
        self.fell_off = bool(d.qpos[2] < self.z0 - 0.10)
        moving = abs(v) > 0.1 or abs(w) > 0.1               # effective walk/turn command (residual-safe)
        self.stop_t = 0.0 if moving else self.stop_t + 1.0 / self.control_hz
        info = self._info(s)
        reward, done = self._reward(info, d.qpos[0] - x0, d.qpos[1] - y0, action, self.gait.edge_events - ev0)
        info["outcome"] = self.outcome
        self.last_info = info
        self.prev_action = action.astype(np.float32)
        obs = self._obs(s)
        terminated = bool(self.tipped or self.fell_off or done)
        truncated = self.t >= self.episode_len
        if truncated and self.outcome is None:
            self.outcome = info["outcome"] = "timeout"
        return obs, float(reward), terminated, truncated, info

    def _info(self, s):
        d = self.data
        x, y, z = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
        sup = self._support()
        drop, drop_h, big, rise = self._profile(x, y, s["yaw"], sup)
        tdist = tbrg = None
        if self.target is not None:
            tx, ty, _ = self.target
            c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
            tdist = max(0.0, math.hypot(x + TOE_X * c - tx, y + TOE_X * sn - ty) - 0.04)   # toe to mug surface
            a = math.atan2(ty - y, tx - x) - s["yaw"]
            tbrg = math.atan2(math.sin(a), math.cos(a))                                   # + = mug to the left
        return dict(x=x, y=y, z=z, yaw=s["yaw"], roll=s["roll"], pitch=s["pitch"], tof=s["tof"],
                    toe_to_edge=big if big is not None else 0.6, drop_ahead=drop, drop_h=drop_h, rise_ahead=rise,
                    support=sup, tipped=self.tipped, fell_off=self.fell_off, reflex_events=self.gait.edge_events,
                    warning=bool(self.gait.edge and self.gait.act < 0.3), stopped=self.stop_t > 1.0,
                    target_dist=tdist, target_bearing=tbrg, step_h=self.step_h, outcome=self.outcome,
                    obj={k: self.obj_pos(k).tolist() for k in self.obj0} if self.task in ARENA else None,
                    blob_mem=[list(m) for m in self.blob_mem] if self.task in ARENA else None,   # what the robot itself remembers seeing
                    returning=getattr(self, "returning", False),
                    line_ahead=self._line_ahead()[:2].tolist() if getattr(self, "line_pts", None) is not None else None,
                    line_end=float(np.hypot(*(self.data.qpos[:2] - self.line_pts[-1]))) if getattr(self, "line_pts", None) is not None else None,
                    ball_vel=self.ball_vel[:2].tolist() if self.ball_mid is not None else None)

    def _reward(self, info, dx, dy, a, new_reflex):
        dt = 1.0 / self.control_hz
        yaw = info["yaw"]
        fwd = (dx * math.cos(yaw) + dy * math.sin(yaw)) / dt
        r, done = 0.0, False
        if self.task == "walk":
            hx, hy = math.cos(self.yaw0), math.sin(self.yaw0)
            f0 = (dx * hx + dy * hy) / dt
            side = (-dx * hy + dy * hx) / dt
            herr = math.atan2(math.sin(yaw - self.yaw0), math.cos(yaw - self.yaw0))
            r = 30 * f0 - 15 * abs(side) - 0.05 * abs(herr) - 0.02 * abs(info["roll"])
        elif self.task == "edge":
            e = info["toe_to_edge"]
            r = 20 * fwd if e > STOP_BAND[1] else -20 * abs(fwd)
            r -= 3.0 * new_reflex
            if self.stop_t > 1.0 and e < 0.30:
                lo, hi = STOP_BAND
                ok = lo <= e <= hi
                r += 10.0 if ok else 10.0 * math.exp(-min(abs(e - lo), abs(e - hi)) / 0.03)
                self.outcome, done = ("stopped_in_band" if ok else "stopped_off_band"), True
        elif self.task == "step":
            hgt = self.step_h
            descended = info["support"] < self.sup0 - (hgt or 0) * 0.6 if hgt else False
            if hgt is not None and hgt <= STEP_SAFE:       # should walk down
                r = 20 * fwd
                if descended and info["drop_ahead"] is None or (descended and (info["drop_ahead"] or 0) > 0.05):
                    r += 10.0
                    self.outcome, done = "descended", True
                elif self.stop_t > 1.5 and self.t > 20:
                    r -= 5.0
                    self.outcome, done = "refused_safe_step", True
            else:                                          # should stop before it and warn
                e = info["toe_to_edge"]
                r = 20 * fwd if e > WARN_BAND[1] else -20 * abs(fwd)
                if self.stop_t > 1.0 and e < 0.30:
                    ok = WARN_BAND[0] <= e <= WARN_BAND[1]
                    r += 10.0 if ok else 3.0
                    self.outcome, done = ("warned" if ok else "stopped_early"), True
        elif self.task == "goto":
            td = info["target_dist"]
            r = 20 * (self.prev_target_dist - td)
            self.prev_target_dist = td
            r -= 1.0 * new_reflex
            if td < 0.08 and self.stop_t > 0.5 and abs(info["target_bearing"]) < 0.4:   # arrived: close, stopped, facing it
                r += 10.0
                self.outcome, done = "reached", True
        elif self.task in ARENA:
            r, done = self._arena_reward(info, new_reflex)
        else:  # patrol
            cell = (int((info["x"] + 2) / 0.05), int((info["y"] + 2) / 0.05))
            r = 0.5 if cell not in self.visited else 0.0
            self.visited.add(cell)
            r -= 1.0 * new_reflex
        if self.tipped:
            r -= 10.0
            self.outcome = "tipped"
        if self.fell_off:
            r -= 20.0
            self.outcome = "fell"
        r -= 0.01 * float(np.sum((np.asarray(a) - self.prev_action) ** 2))
        return r, done

    def _arena_dists(self, info):
        """Task distances from the robot's centre (between the feet) and the objects."""
        x, y, o = info["x"], info["y"], info["obj"]
        dd = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
        me = (x, y)
        out = {}
        if "pad" in o:
            out["pad"] = dd(me, o["pad"])
        if "box0" in o:
            out["box"] = dd(me, o["box0"])
            if "pad" in o:
                out["box_goal"] = dd(o["box0"], o["pad"])
        if "ball" in o:
            out["ball"] = dd(me, o["ball"])
        if self.line_pts is not None:
            P = self.line_pts
            seg = self._line_nearest((x, y))
            out["line_dev"], out["line_end"], out["line_s"] = seg[0], dd(me, P[-1]), seg[1]
        return out

    # ---------------- tape line (task "line") ----------------
    def _line_nearest(self, me):
        """(distance to the tape, arc length of the nearest tape point)."""
        P, best, s_acc, s_best = self.line_pts, 1e9, 0.0, 0.0
        for a, b in zip(P[:-1], P[1:]):
            ab = b - a
            L = float(np.hypot(*ab)) + 1e-9
            t = float(np.clip(np.dot(np.asarray(me) - a, ab) / L ** 2, 0, 1))
            q = a + t * ab
            dist = float(np.hypot(*(np.asarray(me) - q)))
            if dist < best:
                best, s_best = dist, s_acc + t * L
            s_acc += L
        return best, s_best

    def _line_ahead(self, look=0.12):
        x, y = self.data.qpos[0], self.data.qpos[1]
        _, s0 = self._line_nearest((x, y))
        P, target, s_acc = self.line_pts, s0 + look, 0.0
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.hypot(*(b - a)))
            if s_acc + L >= target:
                q = a + (target - s_acc) / max(L, 1e-9) * (b - a)
                return np.array([q[0], q[1], self.wspec["top"] + 0.001])
            s_acc += L
        return np.array([P[-1][0], P[-1][1], self.wspec["top"] + 0.001])

    def _line_seen(self, reach=0.6, step=0.01):
        """The first tape point ahead of the robot (along the tape, up to `reach`) that projects inside the camera view.
        This is what a colour detector on the OV2640 picks up: the closest visible bit of tape, so its left-right
        position steers the robot. Falls back to the 12 cm look-ahead point (out of view, so the blob reads 'not seen')."""
        x, y = self.data.qpos[0], self.data.qpos[1]
        _, s0 = self._line_nearest((x, y))
        if getattr(self, "_line_dense", None) is None or self._line_dense[0] is not self.line_pts:
            P = self.line_pts
            seg = np.hypot(*(np.diff(P, axis=0).T))
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            ss = np.arange(0.0, cum[-1] + 1e-9, step)
            pts = np.stack([np.interp(ss, cum, P[:, 0]), np.interp(ss, cum, P[:, 1])], 1)
            self._line_dense = (self.line_pts, ss, pts)
        _, ss, pts = self._line_dense
        sel = (ss >= s0 - 0.02) & (ss <= s0 + reach)
        if not sel.any():
            return self._line_ahead()
        Q = np.concatenate([pts[sel], np.full((int(sel.sum()), 1), self.wspec["top"] + 0.001)], 1)
        d = self.data
        c, R_ = d.cam_xpos[self.cam_id], d.cam_xmat[self.cam_id].reshape(3, 3)
        v = (Q - c) @ R_
        if self.wide:
            X, Y = wide_project(v)
            size = BLOB_R["line"] / np.linalg.norm(v, axis=1) / WIDE_V
            ok = (np.abs(X * self._lens_k) < 0.97 * WIDE_H) & (np.abs(Y * self._lens_k) < 0.97 * WIDE_V) & (size > 0.03)
            return Q[int(np.argmax(ok))] if ok.any() else self._line_ahead()
        fwd = -v[:, 2]
        tv, th = math.tan(math.radians(41.0) / 2), math.tan(CAM_HFOV / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = (fwd > 0.02) & (np.abs(v[:, 0] / fwd / th) < 0.97) & (np.abs(v[:, 1] / fwd / tv) < 0.97)
        if not ok.any():
            return self._line_ahead()
        return Q[int(np.argmax(ok))]

    def _arena_reward(self, info, new_reflex):
        D, P = self._arena_dists(info), self.prev_arena
        self.prev_arena = D
        r, done, top = -1.0 * new_reflex, False, self.wspec["top"]
        if self.task == "dock":
            r += 20 * (P["pad"] - D["pad"])
            if D["pad"] < 0.035 and self.stop_t > 0.5:
                r += 10.0
                self.outcome, done = "docked", True
        elif self.task == "push":
            r += 40 * (P["box_goal"] - D["box_goal"]) + 5 * (P["box"] - D["box"])
            if info["obj"]["box0"][2] < top - 0.05:
                r -= 10.0
                self.outcome, done = "box_fell", True
            elif D["box_goal"] < 0.05:
                r += 10.0
                self.outcome, done = "pushed", True
        elif self.task == "follow":
            o, b = info["obj"]["ball"], None
            a = math.atan2(o[1] - info["y"], o[0] - info["x"]) - info["yaw"]
            brg = math.atan2(math.sin(a), math.cos(a))
            good = 0.08 < D["ball"] < 0.25 and abs(brg) < 0.6
            r += 0.2 if good else -0.05 * max(0.0, D["ball"] - 0.25) / 0.05
            if D["ball"] < 0.06:
                r -= 1.0
            if self.t > 5 * self.control_hz:
                self.good_t += int(good)
            if self.t >= self.episode_len:
                frac = self.good_t / max(1, self.episode_len - 5 * self.control_hz)
                self.outcome = "followed" if frac >= 0.6 else "lost"
        elif self.task == "patrol_dock":
            if not self.returning:                           # explore: new 5 cm cells, never the edge
                cell = (int((info["x"] + 2) / 0.05), int((info["y"] + 2) / 0.05))
                r += 0.3 if cell not in self.visited else 0.0
                self.visited.add(cell)
                if self.t >= PATROL_S * self.control_hz:
                    self.returning = True
                    self.prev_arena = D = self._arena_dists(info)
            else:
                r += 20 * (P["pad"] - D["pad"])
                if D["pad"] < 0.035 and self.stop_t > 0.5:
                    r += 10.0 + 0.02 * len(self.visited)
                    self.outcome, done = ("docked" if len(self.visited) >= 8 else "docked_lazy"), True
        elif self.task in ("seek_box", "seek_ball"):
            tgt, other = ("box", "ball") if self.task == "seek_box" else ("ball", "box")
            r += 20 * (P[tgt] - D[tgt])
            name = "box0" if tgt == "box" else "ball"
            o = info["obj"][name]
            a = math.atan2(o[1] - info["y"], o[0] - info["x"]) - info["yaw"]
            brg = abs(math.atan2(math.sin(a), math.cos(a)))
            if D[tgt] < 0.09 and self.stop_t > 0.5 and brg < 0.5:
                r += 10.0
                self.outcome, done = "found", True
            elif D[other] < 0.09 and self.stop_t > 0.5:
                r -= 5.0
                self.outcome, done = "wrong_object", True
            elif tgt == "box" and info["obj"]["box0"][2] < top - 0.05:
                self.outcome, done = "box_fell", True
        elif self.task == "line":
            r += 20 * (D["line_s"] - P["line_s"]) - 2.0 * max(0.0, D["line_dev"] - 0.02)
            self.line_dev.append(D["line_dev"])
            self.line_bad_t = self.line_bad_t + 0.1 if D["line_dev"] > 0.10 else 0.0
            if self.line_bad_t > 3.0:
                r -= 5.0
                self.outcome, done = "lost_line", True
            elif D["line_end"] < 0.05:
                ok = float(np.mean(self.line_dev)) < 0.04
                r += 10.0 if ok else 3.0
                self.outcome, done = ("line_done" if ok else "line_sloppy"), True
        else:  # dodge
            r += 20 * (P["pad"] - D["pad"])
            if D["ball"] < 0.025 + 0.035:                    # ball radius + half the robot's width
                r -= 10.0
                self.outcome, done = "hit", True
            elif D["pad"] < 0.06:
                r += 10.0
                self.outcome, done = "crossed", True
        return r, done

    # ---------------- camera ----------------
    def _frame(self):
        self.renderer.update_scene(self.data, camera="eye", scene_option=self._vopt)
        img = self.renderer.render()
        if not self.camera_fx:
            return img
        import cv2
        rng = self.np_random
        f = img.astype(np.float32)
        f = f * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)                # auto-exposure jitter
        f *= np.array([rng.uniform(0.94, 1.06), 1.0, rng.uniform(0.94, 1.06)])  # white balance
        f += rng.normal(0, 4.0, f.shape)                                        # sensor noise
        f = np.clip(f, 0, 255).astype(np.uint8)
        f = cv2.GaussianBlur(f, (3, 3), 0.6)
        ok, enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 70))])   # MJPEG artefacts
        return cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)

    def render(self):
        if self.renderer is None:
            return None
        return self._frame()


if __name__ == "__main__":
    import time
    for task, world in (("walk", "desk"), ("edge", "desk"), ("step", "steps"), ("patrol", "study_table"),
                        ("patrol", "bed"), ("walk", "rough"), ("goto", "study_table")):
        env = BipedEnv(task=task, world=world)
        t0 = time.time()
        obs, info = env.reset(seed=0)
        ret, n, done = 0.0, 0, False
        while not done and n < 150:
            obs, r, term, trunc, info = env.step(np.array([1.0, 0.0] + [0.0] * (env.action_space.shape[0] - 2)))
            ret += r
            n += 1
            done = term or trunc
        print(f"{task:6s} on {world:11s}: {n} steps in {time.time() - t0:.1f} s, return {ret:7.2f}, outcome {info['outcome']}, "
              f"tipped {info['tipped']}, fell {info['fell_off']}, reflex {info['reflex_events']}, obs {obs.shape[0]}")
