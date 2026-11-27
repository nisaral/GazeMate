"""Gymnasium env: GazeMate must find a target and keep it centred in its camera view.

Observation (low-dim, fast to train):
    [u, v, visible, pan, tilt, prev_dpan, prev_dtilt]
    u, v  = target position in image, normalised to [-1, 1] (0,0 = centre). 0 if not visible.
Action: [dpan, dtilt] in [-1, 1] -> scaled to max servo step per control tick.

Sim-to-real features:
    * action latency (Wi-Fi delay) as a queue of `latency_steps` control ticks
    * servo speed limit (SG90 ~ 0.1 s / 60 deg)
    * random target motion, observation noise, randomised camera FOV
Set render_mode="rgb_array" to also get camera images (for world-model data).
"""
from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

XML = Path(__file__).with_name("gazemate.xml")


class GazeMateEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, render_mode=None, control_hz=15, latency_steps=(1, 4),
                 max_step_rad=0.15, episode_len=150, target_speed=0.25, render_size=(240, 320)):
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.substeps = int(round(1.0 / control_hz / self.model.opt.timestep))
        self.latency_range = latency_steps
        self.max_step = max_step_rad
        self.episode_len = episode_len
        self.target_speed = target_speed
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "eye")
        self.mocap_id = self.model.body("target").mocapid[0]
        self.renderer = mujoco.Renderer(self.model, *render_size) if render_mode else None
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-4, 4, (10,), np.float32)
        self.base_fovy = float(self.model.cam_fovy[self.cam_id])
        self.difficulty = 1.0  # 0 = easy (target near centre, slow), 1 = full task

    @classmethod
    def from_params(cls, path, control_hz=15, **kw):
        """Build an env matched to a real robot using sim2real/calibrate.py output."""
        import json
        p = json.loads(Path(path).read_text())
        dt = 1.0 / control_hz
        # Only override what was actually measured; otherwise keep the class defaults.
        if p.get("camera_latency_s") is not None:
            delay = p["camera_latency_s"] + (p.get("http_rtt_s") or 0.0)
            lat = max(0, int(round(delay / dt)))
            kw.setdefault("latency_steps", (max(0, lat - 1), lat + 1))
        if p.get("servo_speed_deg_s"):
            kw.setdefault("max_step_rad", float(min(np.radians(p["servo_speed_deg_s"]) * dt, 0.3)))
        env = cls(control_hz=control_hz, **kw)
        if p.get("est_hfov_deg"):  # convert horizontal FOV to MuJoCo's vertical fovy (4:3)
            hf = np.radians(p["est_hfov_deg"]) / 2
            env.base_fovy = float(np.degrees(2 * np.arctan(np.tan(hf) * 3 / 4)))
        return env

    # ---------- helpers ----------
    def _project(self):
        """Pinhole projection of target into the 'eye' camera. Returns (u, v, visible)."""
        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        p = cam_mat.T @ (self.data.mocap_pos[self.mocap_id] - cam_pos)  # camera frame
        if p[2] >= 0:  # MuJoCo cameras look along -Z
            return 0.0, 0.0, 0.0
        f = 1.0 / np.tan(np.radians(self.model.cam_fovy[self.cam_id]) / 2)
        aspect = 320 / 240
        u = (f * p[0] / -p[2]) / aspect
        v = f * p[1] / -p[2]
        if abs(u) > 1 or abs(v) > 1:
            return 0.0, 0.0, 0.0
        return float(u), float(v), 1.0

    def _half_fov(self):
        vf = np.radians(self.model.cam_fovy[self.cam_id]) / 2
        return np.arctan(np.tan(vf) * 320 / 240), vf

    def _target_angle_error(self):
        """Angle between camera axis and target direction (privileged; reward shaping only)."""
        cam_pos = self.data.cam_xpos[self.cam_id]
        fwd = -self.data.cam_xmat[self.cam_id].reshape(3, 3)[:, 2]
        d = self.data.mocap_pos[self.mocap_id] - cam_pos
        return float(np.arccos(np.clip(fwd @ d / np.linalg.norm(d), -1, 1)))

    def _obs(self):
        u, v, vis = self._project()
        if vis:
            u += self.np_random.normal(0, 0.01)
            v += self.np_random.normal(0, 0.01)
        q = self.data.qpos
        if vis:  # remember where (in joint space) the target was last seen
            hx, hy = self._half_fov()
            self.last_seen = np.array([q[0] - u * hx, q[1] + v * hy])
            self.since_seen = 0
        else:
            self.since_seen += 1
        rel = self.last_seen - q[:2]
        mem = [rel[0], rel[1], min(self.since_seen / 30.0, 1.0)]
        obs = np.array([u, v, vis, q[0], q[1], *self.prev_action, *mem], dtype=np.float32)
        return obs, (u, v, vis)

    def _move_target(self):
        self.target_vel += self.np_random.normal(0, 0.05, 3) * np.array([1, 1, 0.3])
        vmax = self.target_speed * (0.3 + 0.7 * self.difficulty)
        self.target_vel = np.clip(self.target_vel, -vmax, vmax)
        pos = self.data.mocap_pos[self.mocap_id] + self.target_vel / 15
        r = np.linalg.norm(pos[:2])
        if r < 0.35 or r > 1.0:  # stay on the desk, in front of / around the robot
            self.target_vel[:2] *= -1
            pos = self.data.mocap_pos[self.mocap_id]
        pos[2] = np.clip(pos[2], 0.38, 0.8)
        self.data.mocap_pos[self.mocap_id] = pos

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.model.cam_fovy[self.cam_id] = self.base_fovy * self.np_random.uniform(0.9, 1.1)
        start = self.np_random.uniform([-1.2, -0.6], [1.2, 0.6])
        # curriculum: target spawns near where the camera looks, spreading out with difficulty
        spread = 0.3 + (np.pi * 0.6) * self.difficulty
        ang = float(np.clip(start[0] + self.np_random.uniform(-spread, spread),
                            -np.pi * 0.6, np.pi * 0.6))
        r = self.np_random.uniform(0.4, 0.9)
        self.data.mocap_pos[self.mocap_id] = [r * np.cos(ang), r * np.sin(ang),
                                              self.np_random.uniform(0.4, 0.7)]
        self.target_vel = np.zeros(3)
        self.last_seen = start.copy()
        self.since_seen = 30
        self.data.qpos[:2] = start
        self.data.ctrl[:] = start
        mujoco.mj_forward(self.model, self.data)
        latency = self.np_random.integers(self.latency_range[0], self.latency_range[1] + 1)
        self.queue = deque([np.zeros(2)] * latency)
        self.prev_action = np.zeros(2)
        self.t = 0
        obs, _ = self._obs()
        return obs, {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.queue.append(action)
        delayed = self.queue.popleft()  # what actually reaches the servos now
        lo, hi = self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        self.data.ctrl[:] = np.clip(self.data.ctrl + delayed * self.max_step, lo, hi)
        self._move_target()
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1

        obs, (u, v, vis) = self._obs()
        dist = np.hypot(u, v)
        if vis:
            reward = 1.0 - dist                          # see it, and centre it
        else:                                            # search: guided toward the target
            reward = -0.2 - 0.3 * self._target_angle_error() / np.pi
        reward -= 0.05 * float(np.sum((action - self.prev_action) ** 2))  # smoothness
        self.prev_action = action
        obs[5:7] = action
        truncated = self.t >= self.episode_len
        return obs, float(reward), False, truncated, {"visible": vis, "dist": dist}

    def render(self):
        if self.renderer is None:
            return None
        self.renderer.update_scene(self.data, camera="eye")
        return self.renderer.render()


if __name__ == "__main__":
    env = GazeMateEnv()
    obs, _ = env.reset(seed=0)
    total = 0.0
    for _ in range(150):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
    print("random policy return:", round(total, 2))
