"""Scripted moves and turn-by-angle for the GazeMate biped: more things it can do, with no brain and no extra parts.

Reference for firmware/gazemate_walker/moves.h (ported line by line, checked by tests/test_moves.py). Moves only use
the four MK 3.1 servos (hip yaw, ankle roll); Biped+ knees hold their standing crouch.

    MovePlayer  keyframe moves (sway, twist, wave, dance). Each keyframe is reached with a smooth cosine blend from
                the previous one; the first starts from wherever the joints are. The fall reflex still applies: a
                tilt past fall_rad aborts the move (the gait engine then goes limp as usual).
    Turner      turn on the spot by an angle with the gyro heading: the walking gait with v = 0 and w from the
                heading error, stopping `lead` rad early because the gait takes ~0.6 s to fade out.
Joint order: [hip_L, hip_R, ankle_L, ankle_R] before mounting signs and trims (applied here, as in gait.py).
sim/biped/check_moves.py scores every move in the simulator on randomised robots.
"""
import math

A, H, W = 0.22, 0.30, 0.30          # ankle lean, hip twist, wave swing (rad); the walking gait uses 0.25-0.30 / 0.35-0.52
Z = (0.0, 0.0, 0.0, 0.0)
# name -> [(seconds to reach, (hip_L, hip_R, ankle_L, ankle_R)), ...]; every move ends back at the standing pose
MOVES = {
    "sway": [(0.4, (0, 0, A, A)), (0.6, (0, 0, -A, -A)), (0.6, (0, 0, A, A)), (0.6, (0, 0, -A, -A)), (0.4, Z)],
    "twist": [(0.3, (H, -H, 0, 0)), (0.4, (-H, H, 0, 0)), (0.4, (H, -H, 0, 0)), (0.4, (-H, H, 0, 0)), (0.3, Z)],
    "wave": [(0.5, (0, 0, A, A)), (0.25, (W, W, A, A)), (0.25, (-W, -W, A, A)), (0.25, (W, W, A, A)),
             (0.25, (-W, -W, A, A)), (0.3, (0, 0, A, A)), (0.5, Z)],
    "dance": [(0.4, (H, -H, A, A)), (0.4, (-H, H, -A, -A)), (0.4, (H, -H, A, A)), (0.4, (-H, H, -A, -A)),
              (0.4, (H, -H, A, A)), (0.4, (-H, H, -A, -A)), (0.4, Z)],
}
MOVE_NAMES = list(MOVES)


class MovePlayer:
    def __init__(self, gait_params):
        self.p = gait_params
        self.on = False
        self.aborted = False

    def _servo(self, k):                     # unit pose -> servo targets (mounting signs, trims, knee crouch)
        p = self.p
        q = [p["hip_sign"][0] * k[0] + p["hip_off"][0], p["hip_sign"][1] * k[1] + p["hip_off"][1],
             p["ankle_sign"][0] * k[2] + p["ankle_off"][0], p["ankle_sign"][1] * k[3] + p["ankle_off"][1]]
        if p.get("knees"):
            q += [p["knee_crouch"], p["knee_crouch"]]
        return q

    def start(self, name, q_now):
        if name not in MOVES:
            return False
        self.kf = MOVES[name]
        self.i, self.t = 0, 0.0
        self.q0 = list(q_now[:len(self._servo(Z))])
        self.on, self.aborted = True, False
        return True

    def step(self, dt, roll=0.0, pitch=0.0):
        """One tick. Returns joint targets, or None when the move has finished (or was aborted by a fall)."""
        if not self.on:
            return None
        if max(abs(roll), abs(pitch)) > self.p["fall_rad"]:
            self.on, self.aborted = False, True
            return None
        self.t += dt
        while self.i < len(self.kf) and self.t >= self.kf[self.i][0] - 1e-6:
            self.t -= self.kf[self.i][0]
            self.q0 = self._servo(self.kf[self.i][1])
            self.i += 1
        if self.i >= len(self.kf):
            self.on = False
            return None
        dur, k = self.kf[self.i]
        tgt = self._servo(k)
        s = 0.5 - 0.5 * math.cos(math.pi * min(1.0, self.t / dur))
        return [a + (b - a) * s for a, b in zip(self.q0, tgt)]


class Turner:
    def __init__(self, lead=0.12, w_min=0.35, w_max=0.8, gain=1.5, timeout=10.0):
        self.lead, self.w_min, self.w_max, self.gain, self.timeout = lead, w_min, w_max, gain, timeout
        self.on = False

    def start(self, angle, heading):
        self.target = heading + angle
        self.t = 0.0
        self.on = True

    def step(self, dt, heading):
        """Returns the gait turn command w; sets on = False when done (w is then 0)."""
        if not self.on:
            return 0.0
        self.t += dt
        err = self.target - heading
        if abs(err) < self.lead or self.t > self.timeout:
            self.on = False
            return 0.0
        mag = max(self.w_min, min(self.w_max, self.gain * abs(err)))
        return mag if err > 0 else -mag
