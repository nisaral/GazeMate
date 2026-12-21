"""Controllers compared on the biped benchmark. All of them see only what the real robot can sense.

    scripted      fixed oscillator gait, full forward. Safety comes only from the on-robot reflexes.
    rules         deterministic state machine on the robot's own sensors:
                    - heading hold: P-control on the gyro-integrated heading
                    - drop estimate from the VL53L0X jump: h = (d - d_desk) / sqrt(2)  (45 deg beam)
                      h <= STEP_SAFE -> slow down and walk down it;  h > STEP_SAFE -> stop and warn
                    - obstacle: reading shorter than the desk by > 1 cm -> turn away, then hold the new heading
                    - rough ground: |roll| or |pitch| > 8 deg -> half speed
    rules_vision  rules + classical computer vision on the camera frame:
                    - ground segmentation: learn the surface colour from the bottom of the first frame, find
                      where that surface ends straight ahead, and convert the image row to a distance with the
                      camera height, tilt and field of view. Stops 7-12 cm before an edge it can see.
                    - colour detection (HSV) of the red mug, visual servoing towards it
    ppo           PPO policy trained in the twin (checkpoints/ppo_biped_<task>_<mode>.zip)
    world_model   RSSM world model + planner (not trained yet; the benchmark marks it pending)

Each controller: reset(env_info) once per episode, act(obs, frame=None) -> action (np.array).
Observation layout: see biped_env.py (command mode: heading at index 16, detector values after the action).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from biped_env import BLOB_MEM_S, CAM_HFOV, STEP_SAFE, WIDE_H, WIDE_V, lens_name  # noqa: E402

SQ2 = math.sqrt(2)
CAM_H, CAM_TILT, CAM_FOVY = 0.126, math.radians(25), math.radians(41)   # matches model.py


class Scripted:
    name, needs_frame = "scripted", False

    def __init__(self, task, na=2):
        self.task, self.na = task, na

    def reset(self, info=None):
        pass

    def act(self, obs, frame=None):
        return np.array([1.0, 0.0] + [0.0] * (self.na - 2))


class Rules:
    name, needs_frame = "rules", False

    def __init__(self, task, na=2, seed=0):
        self.task, self.na = task, na
        self.rng = np.random.default_rng(seed)
        self.state_log = []

    def reset(self, info=None):
        self.d0s, self.d0, self.hist = [], None, []
        self.mode, self.t_mode, self.heading_ref = "walk", 0.0, 0.0
        self.turn_dir = 1.0
        self.warned = False
        self.t = 0

    # --- shared sensor logic ---
    def _tof(self, obs):
        return float(obs[5]) * 0.5

    def _heading(self, obs):
        return float(obs[16]) * math.pi

    def _hold(self, obs, gain=1.5):
        err = math.atan2(math.sin(self._heading(obs) - self.heading_ref), math.cos(self._heading(obs) - self.heading_ref))
        return float(np.clip(-gain * err, -0.6, 0.6))

    def _set(self, mode):
        if mode != self.mode:
            self.mode, self.t_mode = mode, 0.0

    def sense(self, obs):
        self.hist = (getattr(self, "hist", []) + [self._tof(obs)])[-3:]
        d = float(np.median(self.hist))                                   # median of 3: rejects gait-rocking spikes
        if self.d0 is None:
            self.d0s.append(d)
            if len(self.d0s) >= 3:
                self.d0 = float(np.median(self.d0s))
            return None, None
        h = (d - self.d0) / SQ2 if d > self.d0 + 0.006 else 0.0          # drop height estimate
        obstacle = d < self.d0 - 0.010
        return h, obstacle

    def base_action(self, obs):
        """Returns (v, w) or None if the rules have nothing to override."""
        dt = 0.1
        self.t += 1
        self.t_mode += dt
        h, obstacle = self.sense(obs)
        if h is None:
            return 0.0, 0.0
        reflex = obs[6] > 0.5
        rough = abs(obs[0]) > math.radians(8) or abs(obs[1]) > math.radians(8)
        if self.mode == "warn":
            if self.task in ("step", "edge") or self.t_mode < 1.5:
                return 0.0, 0.0                                     # stand still: the warning is raised
            self._set("turn")
            self.turn_dir = self.rng.choice([-1.0, 1.0])
            self.turn_len = self.rng.uniform(2.5, 4.0)
        if self.mode == "turn":
            if self.t_mode < self.turn_len:
                return 0.0, self.turn_dir
            self.heading_ref = self._heading(obs)
            self._set("walk")
        if reflex or h > STEP_SAFE + 0.004:
            self.warned = True
            self._set("warn")
            return 0.0, 0.0
        if obstacle and self.task != "step":
            self._set("turn")
            self.turn_dir = self.rng.choice([-1.0, 1.0])
            self.turn_len = self.rng.uniform(1.5, 2.5)
            return 0.0, self.turn_dir
        v = 0.5 if (h > 0.003 or rough) else 1.0                    # slow for small steps and rough ground
        return v, self._hold(obs)

    def act(self, obs, frame=None):
        v, w = self.base_action(obs)
        return np.array([v, w] + [0.0] * (self.na - 2))


class RulesVision(Rules):
    name, needs_frame = "rules_vision", True

    def reset(self, info=None):
        super().reset(info)
        self.ref = None
        self.det = None

    def edge_distance(self, frame):
        """Classical ground segmentation: distance (m, from the camera) to where the surface ends ahead."""
        import cv2
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
        H, Wd = hsv.shape[:2]
        if self.ref is None:                                        # surface colour = bottom-centre of first frame
            patch = hsv[int(H * 0.8):, int(Wd * 0.35):int(Wd * 0.65)].reshape(-1, 3)
            self.ref = np.median(patch, 0)
            self.tol = np.maximum(patch.std(0) * 3, [8, 40, 40])
        dh = np.abs(hsv[..., 0] - self.ref[0])
        dh = np.minimum(dh, 180 - dh)
        mask = (dh < self.tol[0]) & (np.abs(hsv[..., 1] - self.ref[1]) < self.tol[1]) & (np.abs(hsv[..., 2] - self.ref[2]) < self.tol[2])
        col = mask[:, int(Wd * 0.4):int(Wd * 0.6)].mean(1) > 0.5      # centre strip, per row
        if not col[-1]:
            return 0.0                                              # surface already gone at the bottom row
        row = H - 1
        while row > 0 and col[row - 1]:
            row -= 1
        # image row -> angle below horizontal -> ground distance
        fy = (H / 2) / math.tan(CAM_FOVY / 2)
        ang = CAM_TILT + math.atan((row - H / 2) / fy)
        if ang <= 0.02:
            return 9.0                                              # surface reaches the horizon: no edge
        return CAM_H / math.tan(ang)

    def act(self, obs, frame=None):
        v, w = self.base_action(obs)
        if frame is not None and self.mode == "walk" and self.d0 is not None:
            e = self.edge_distance(frame) + 0.017                   # lens is 1.7 cm ahead of the toes: distance from the toes
            if self.task in ("edge", "patrol", "goto") or (self.task == "step" and e < 0.10):
                if e < 0.115:                                       # 7-12 cm band, before the reflex zone
                    self.warned = True
                    self._set("warn")
                    v, w = 0.0, 0.0
                elif e < 0.18:
                    v = min(v, 0.5)
            if self.task == "goto":
                u, _, vis, area = obs[-4:]
                if vis > 0.5 and self.mode == "walk":
                    w = float(np.clip(-1.8 * u, -0.8, 0.8))
                    v = 0.0 if area > 0.55 else (0.5 if area > 0.25 else v)
                    self.heading_ref = self._heading(obs)
                elif self.mode == "walk" and self.t > 5:
                    v, w = 0.3, 0.5                                 # search: slow arc
        return np.array([v, w] + [0.0] * (self.na - 2))


class PPOPolicy:
    name, needs_frame = "ppo", False

    def __init__(self, path):
        from stable_baselines3 import PPO
        self.model = PPO.load(path, device="cpu")

    def reset(self, info=None):
        pass

    def act(self, obs, frame=None):
        return self.model.predict(obs, deterministic=True)[0]


CAM_NOW_S = 0.25     # blob memory younger than this counts as "seen now" (the detector misses ~5% of frames)
LINE_CREEP_S = 4.5   # line: keep walking straight this long after the tape leaves the bottom of the view
PATROL_TURN_E = 0.16 # patrol: turn in place when the edge sensor reads closer than this (m)
DOCK_HOLD_S = 6.0    # then stand still this long before searching again (the pad is under the robot)
DOCK_CREEP_S = float(os.environ.get('GAZEMATE_DOCK_CREEP', 4.0))   # blind walk after the pad leaves the view, steered by gyro: 3.8 s and 4.3 s both 20/20
CAM_TASKS = set(os.environ.get('GAZEMATE_CAM_TASKS', 'push').split(','))   # tasks whose expert uses only the camera (dodge from the camera alone: 8/20, the ball comes from the side)
DODGE_NEAR_SZ = float(os.environ.get('GAZEMATE_DODGE_SZ', 0.17))     # ball nearer than ~40 cm and in front: wait
DODGE_GAP = 0.12     # teacher: closest the ball's centre may pass (m); a hit is < 0.06
PUSH_LEAD = float(os.environ.get('GAZEMATE_PUSH_LEAD', 1.0))         # how far past the box to aim, away from the pad
PUSH_BLIND_S = float(os.environ.get("GAZEMATE_PUSH_BLIND", 15.0))  # keep pushing this long after the box slides under the camera
SEEK_CREEP_S = 2.1  # blind walk after target box/ball leaves the bottom edge so toes stop ~7.5 cm in front

# The 160 deg lens sees the floor almost down to the toes, so the blind walks after an object leaves the view are much
# shorter; objects also look smaller by WIDE_SZ.
WIDE_SZ = math.tan(math.radians(20.5)) / WIDE_V
WIDE_DOCK_CREEP_S, WIDE_LINE_CREEP_S, WIDE_SEEK_CREEP_S = 2.0, 2.5, 0.3


class Oracle:
    """Privileged teacher: uses the simulator's ground truth (true edge distance, step height, heading, mug position).
    It cannot run on the real robot. It provides demonstrations for imitation-based learners (the world action model)
    and an upper reference line in the benchmark."""
    name, needs_frame, needs_info = "oracle", False, True

    def __init__(self, task, na=2, seed=0):
        self.task, self.na = task, na
        self.rng = np.random.default_rng(seed)
        self.wide = lens_name() == "wide"
        self.dock_creep = WIDE_DOCK_CREEP_S if self.wide else DOCK_CREEP_S
        self.line_creep = WIDE_LINE_CREEP_S if self.wide else LINE_CREEP_S
        self.seek_creep = WIDE_SEEK_CREEP_S if self.wide else SEEK_CREEP_S
        self.sz_k = WIDE_SZ if self.wide else 1.0

    def reset(self, info=None):
        self.info = info or {}
        self.yaw_ref = self.info.get("yaw", 0.0)
        self.turn_t, self.turn_dir, self.t, self.detour_t = 0.0, 1.0, 0, 0.0
        self.mode_push = False
        self.wp = None
        self.tof_d0s, self.tof_d0, self.tof_hist = [], None, []
        self.spin_dir = 1.0

    def act(self, obs, frame=None, info=None):
        i = info or self.info
        self.t += 1
        herr = math.atan2(math.sin(i["yaw"] - self.yaw_ref), math.cos(i["yaw"] - self.yaw_ref))
        hold = float(np.clip(-1.5 * herr, -0.6, 0.6))
        e = i["toe_to_edge"]
        if self.task == "walk":
            v, w = 1.0, hold
            if i.get("rise_ahead") is not None and i["rise_ahead"] < 0.03:
                v = 0.6                                              # careful over the threshold / bumps
        elif self.task == "edge":
            v = float(np.clip((e - 0.095) / 0.08, 0, 1)); v = v if v > 0.25 else 0.0   # below ~0.25 the gait barely moves
            w = hold if v > 0 else 0.0
        elif self.task == "step":
            hgt = i.get("step_h")
            if hgt is not None and hgt <= STEP_SAFE:
                v, w = 0.6, hold
            else:
                v = float(np.clip((e - 0.07) / 0.08, 0, 1)); v = v if v > 0.25 else 0.0
                w = hold if v > 0 else 0.0
        elif self.task == "goto":
            td, brg = i.get("target_dist"), i.get("target_bearing") or 0.0
            if td is None:
                return np.array([0.0, 0.0] + [0.0] * (self.na - 2))
            v = 0.0 if td < 0.07 else float(np.clip(td / 0.15, 0.4, 1.0))    # the body touches the mug at ~6 cm toe distance
            w = float(np.clip(2.0 * brg, -0.8, 0.8))               # mug to the left (brg > 0) -> turn left
            if abs(brg) > 0.6:
                v = 0.0
            blocked = e < 0.12 or (i.get("rise_ahead") is not None and i["rise_ahead"] < 0.05 and td > 0.09)
            if blocked:                                          # go around: turn one way until clear, then commit
                if self.detour_t <= 0:
                    self.turn_dir = 1.0 if brg >= 0 else -1.0
                self.detour_t = 2.0
                v, w = 0.0, self.turn_dir
            elif self.detour_t > 0:
                self.detour_t -= 0.1
                v, w = 1.0, 0.0
        elif self.task in ("dock", "push", "follow", "dodge", "patrol_dock", "seek_box", "seek_ball", "line"):
            v, w = self._arena(i, e, obs)
        else:                                                        # patrol
            danger = e < 0.14 or (i.get("rise_ahead") is not None and i["rise_ahead"] < 0.05)
            if self.turn_t > 0:
                self.turn_t -= 0.1
                v, w = 0.0, self.turn_dir
                if self.turn_t <= 0:
                    self.yaw_ref = i["yaw"]
            elif danger:
                self.turn_t, self.turn_dir = self.rng.uniform(1.5, 3.0), self.rng.choice([-1.0, 1.0])
                v, w = 0.0, self.turn_dir
            else:
                v, w = 1.0, hold
        return np.array([v, w] + [0.0] * (self.na - 2))


    # ---------------- arena tasks (privileged: true object positions and the ball's velocity) ----------------
    @staticmethod
    def _rel(i, p):
        dx, dy = p[0] - i["x"], p[1] - i["y"]
        a = math.atan2(dy, dx) - i["yaw"]
        return math.hypot(dx, dy), math.atan2(math.sin(a), math.cos(a))

    def _goto(self, i, p, stop_r, slow_r=0.12):
        d, b = self._rel(i, p)
        w = float(np.clip(2.0 * b, -0.8, 0.8))
        v = 0.0 if d < stop_r or abs(b) > 0.5 else float(np.clip(d / slow_r, 0.4, 1.0))
        return v, w, d, b

    def _cam_bearing(self, u):
        """Blob u (+ = right of image centre, -1..1) -> bearing in radians (+ = left), from the OV2640's view angle."""
        if self.wide:
            return -u * WIDE_H
        return -math.atan(u * math.tan(CAM_HFOV / 2))

    def _cam_home(self, i):
        """Dock using only the camera's pad blob memory [u, v, seconds since seen]: steer on it while seen, walk
        straight a fixed time once it slides under the bottom edge, then stop; otherwise turn in place to search."""
        m = i.get("blob_mem") and i["blob_mem"][0]
        if m and m[2] < CAM_NOW_S:
            b = self._cam_bearing(m[0])
            return (1.0 if abs(b) < 0.5 else 0.0), float(np.clip(1.5 * b, -0.8, 0.8))
        if m and m[2] < self.dock_creep and m[1] < -0.5 and abs(m[0]) > 1.0:   # left by a bottom corner: face it first
            return 0.0, (0.8 if m[0] < 0 else -0.8)
        if m and m[2] < self.dock_creep + DOCK_HOLD_S and m[1] < -0.5:   # slid under the bottom edge: blind walk, then hold still
            # walk on, steering at where the gyro says the pad now is
            return (1.0, float(np.clip(1.5 * self._cam_bearing(m[0]), -0.6, 0.6))) if m[2] < self.dock_creep else (0.0, 0.0)
        return 0.0, (0.8 if not m or m[0] <= 0 else -0.8)

    def _edge_drop(self, obs):
        """Sensor-only desk-edge guard from the 45 deg ToF beam (obs[5]) and latched edge reflex (obs[6])."""
        if obs is None or len(obs) <= 6:
            return False
        tof = float(obs[5]) * 0.5
        self.tof_hist = (self.tof_hist + [tof])[-3:]
        d = float(np.median(self.tof_hist))
        if self.tof_d0 is None:
            self.tof_d0s.append(d)
            if len(self.tof_d0s) >= 3:
                self.tof_d0 = float(np.median(self.tof_d0s))
            return False
        return float(obs[6]) > 0.5 or d > self.tof_d0 + 0.025

    def _cam_seek(self, i, obs, hold_s=DOCK_HOLD_S, near_sz=0.60):
        """Sensor-only visual seek: servo on target blob + gyro memory, creep after bottom exit, then stop."""
        creep_s, near_sz = self.seek_creep, near_sz * self.sz_k
        if obs is not None and len(obs) >= 14:
            u, _, vis, sz, mu, mv, age_frac = [float(x) for x in obs[-14:-7]]
            age_s = age_frac * BLOB_MEM_S
        else:
            m = i.get("blob_mem") and i["blob_mem"][0]
            mu, mv, age_s = (m[0], m[1], m[2]) if m else (0.0, 0.0, BLOB_MEM_S)
            u, vis, sz = mu, (1.0 if m and age_s < CAM_NOW_S else 0.0), 0.0
        if vis > 0.5:
            self.spin_dir = 1.0 if u <= 0 else -1.0
        if age_s < CAM_NOW_S:
            b = self._cam_bearing(u if vis > 0.5 else mu)
            if near_sz and vis > 0.5 and sz >= near_sz and abs(b) < 0.45:
                return 0.0, 0.0
            return (1.0 if abs(b) < 0.5 else 0.0), float(np.clip(1.8 * b, -0.8, 0.8))
        if age_s < 0.7 and abs(mu) <= 1.1:
            return 0.0, float(np.clip(1.8 * self._cam_bearing(mu), -0.8, 0.8))
        if age_s < creep_s and mv < -0.5 and abs(mu) > 1.0:
            return 0.0, (0.8 if mu < 0 else -0.8)
        if age_s < creep_s + hold_s and mv < -0.5:
            return (1.0, float(np.clip(1.5 * self._cam_bearing(mu), -0.6, 0.6))) if age_s < creep_s else (0.0, 0.0)
        return 0.0, 0.8 * self.spin_dir

    @staticmethod
    def _slot(obs, k):
        """Camera slot k of the arena input: u, v, visible, size, memory u, memory v, seconds since seen."""
        s = [float(x) for x in obs[len(obs) - 14 + 7 * k: len(obs) - 7 + 7 * k]]
        return s[0], s[1], s[2] > 0.5, s[3], s[4], s[5], s[6] * BLOB_MEM_S

    def _cam_dodge(self, i, obs):
        """Cross to the pad (camera dock rule) but stand still while the ball is near and in front."""
        v, w = self._cam_home(i)
        u, _, vis, sz, mu, mv, age = self._slot(obs, 1)
        if (vis and sz > DODGE_NEAR_SZ * self.sz_k and abs(u) < 0.9) or (not vis and age < 1.0 and mv < -0.3 and abs(mu) < 1.2):
            v = 0.0
        return v, w

    def _cam_push(self, obs):
        """Push with the box and pad blobs only: aim a little past the box on the side away from the pad so the robot
        swings onto the pad-box line, walk into the box, then (box under the camera) steer on the pad."""
        ub, _, bvis, bsz, bmu, bmv, bage = self._slot(obs, 0)
        up, _, pvis, _, pmu, _, page = self._slot(obs, 1)
        bp = self._cam_bearing(up if pvis else pmu) if page < 3.0 else None
        if bvis:
            bb = self._cam_bearing(ub)
            aim = bb + PUSH_LEAD * (bb - bp) if bp is not None else bb
            return (0.6 if abs(aim) < 0.5 else 0.0), float(np.clip(2.0 * aim, -0.6, 0.6))
        if bage < PUSH_BLIND_S and bmv < -0.5:                        # box under the camera: we are pushing it
            if bp is not None:
                return 1.0, float(np.clip(1.5 * bp, -0.5, 0.5))
            return 1.0, float(np.clip(1.5 * self._cam_bearing(bmu), -0.5, 0.5))
        if bage >= BLOB_MEM_S - 0.5 and bp is not None:              # box never seen (too close to see at the start):
            return (1.0 if abs(bp) < 0.5 else 0.0), float(np.clip(1.5 * bp, -0.6, 0.6))   # it sits between us and the pad
        return 0.0, (0.8 if bmu <= 0 else -0.8)

    def _arena(self, i, e, obs=None):
        o = i["obj"]
        drop = self._edge_drop(obs)
        cam = obs is not None and len(obs) >= 22
        if self.task == "dock":
            v, w = self._cam_home(i)
        elif self.task == "push" and cam and "push" in CAM_TASKS:
            v, w = self._cam_push(obs)
        elif self.task == "dodge" and cam and "dodge" in CAM_TASKS:
            v, w = self._cam_dodge(i, obs)
        elif self.task == "push":
            bx, by, gx, gy = o["box0"][0], o["box0"][1], o["pad"][0], o["pad"][1]
            gd = math.hypot(gx - bx, gy - by) + 1e-9
            ux, uy = (gx - bx) / gd, (gy - by) / gd
            behind = (bx - 0.085 * ux, by - 0.085 * uy)               # stand behind the box, in line with the goal
            db, bb = self._rel(i, (bx, by))
            dp, _ = self._rel(i, behind)
            push_dir = math.atan2(uy, ux)
            herr = math.atan2(math.sin(push_dir - i["yaw"]), math.cos(push_dir - i["yaw"]))
            ahead = (bx - i["x"]) * ux + (by - i["y"]) * uy           # robot behind the box along the push line?
            lateral = abs(-(bx - i["x"]) * uy + (by - i["y"]) * ux)
            if self.mode_push and (lateral > 0.035 or ahead < 0.02 or abs(herr) > 0.6):
                self.mode_push = False
            if not self.mode_push and dp < 0.025 and abs(herr) < 0.25:
                self.mode_push = True
            if self.mode_push:                                       # walk the box towards the goal, steering on both
                v = 0.6
                w = float(np.clip(1.5 * herr + 3.0 * bb, -0.6, 0.6))
            elif dp < 0.025:                                         # in place: turn to face the push line
                v, w = 0.0, float(np.clip(2.0 * herr, -0.8, 0.8))
            else:                                                    # walk to the spot behind the box, around it if needed
                tgt = behind
                if db < 0.09 and ahead < 0.03:                       # on the wrong side: side-step around the box first
                    side = 1.0 if (-(bx - i["x"]) * uy + (by - i["y"]) * ux) < 0 else -1.0
                    tgt = (bx - 0.12 * ux + side * 0.10 * -uy, by - 0.12 * uy + side * 0.10 * ux)
                v, w, _, _ = self._goto(i, tgt, 0.02, 0.08)
        elif self.task == "follow":
            d, b = self._rel(i, o["ball"])
            w = float(np.clip(2.0 * b, -0.8, 0.8))
            v = float(np.clip((d - 0.15) / 0.06, 0.0, 1.0)) if abs(b) < 0.6 else 0.0
            v = v if v > 0.3 else 0.0
        elif self.task == "patrol_dock":
            returning = i.get("returning") or (obs is not None and len(obs) >= 22 and float(obs[-22]) > 0.5)
            if returning:                                            # "go home": exactly the dock rule (same task input)
                v, w = self._cam_home(i)
            elif self.turn_t > 0:
                self.turn_t -= 0.1
                v, w = 0.0, self.turn_dir
            elif drop:                                               # explore using sensor ToF/reflex instead of toe_to_edge
                self.turn_t = 1.8
                v, w = 0.0, self.turn_dir
            else:
                v, w = 1.0, 0.0
        elif self.task in ("seek_box", "seek_ball"):
            v, w = self._cam_seek(i, obs)
        elif self.task == "line":
            # Camera only: steer on the nearest visible bit of tape; when the tape slides under the camera's bottom
            # edge keep walking straight (the line's end is reached on the way); if it is lost, turn towards where it went.
            m = i.get("blob_mem") and i["blob_mem"][0]
            if m and m[2] < CAM_NOW_S:
                b = self._cam_bearing(m[0])
                w = float(np.clip(2.5 * b, -0.8, 0.8))
                v = 0.8 if abs(b) < 0.5 else 0.0
            elif m and m[2] < self.line_creep and m[1] < -0.5:
                v, w = 0.8, float(np.clip(1.5 * self._cam_bearing(m[0]), -0.6, 0.6))
            else:
                v, w = 0.0, (0.6 if not m or m[0] <= 0 else -0.6)
        else:                                                        # dodge
            v, w, d, b = self._goto(i, o["pad"], 0.04)
            bp, bv = np.array(o["ball"][:2]), np.array(i["ball_vel"] or [0.0, 0.0])
            me = np.array([i["x"], i["y"]])
            hd = np.array([math.cos(i["yaw"]), math.sin(i["yaw"])])
            if np.linalg.norm(bv) > 1e-3:                            # imagine 4 s of the ball rolling while I walk or wait
                t = 0.1 * np.arange(41)[:, None]
                walk = np.linalg.norm(me + hd * 0.035 * t - bp - bv * t, axis=1).min()
                wait = np.linalg.norm(me - bp - bv * t, axis=1).min()
                if walk < DODGE_GAP and wait > walk:                 # wait only if that is the safer choice: standing
                    v = 0.0                                          # still in the ball's path gets hit too
        if (drop if self.task in ("dock", "patrol_dock", "seek_box", "seek_ball", "line") else e < 0.10) and v > 0:
            v = 0.0
        return v, w


def make(name, task, na=2, seed=0, ckpt_dir=None):
    if name == "oracle":
        return Oracle(task, na, seed)
    if name == "scripted":
        return Scripted(task, na)
    if name == "rules":
        return Rules(task, na, seed)
    if name == "rules_vision":
        return RulesVision(task, na, seed)
    if name == "ppo":
        return PPOPolicy(str(ckpt_dir))
    raise ValueError(name)
