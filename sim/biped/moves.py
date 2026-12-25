"""Scripted moves and turn-by-angle for the GazeMate biped: more things it can do, with no brain and no extra parts.

Reference for firmware/gazemate_walker/moves.h (ported line by line, checked by tests/test_moves.py). Moves only use
the four MK 3.1 servos (hip yaw, ankle roll); Biped+ knees hold their standing crouch.

    MovePlayer  keyframe moves (sway, twist, wave, dance). Each keyframe is reached with a smooth cosine blend from
                the previous one; the first starts from wherever the joints are. The fall reflex still applies: a
                tilt past fall_rad aborts the move (the gait engine then goes limp as usual).
    Turner      turn on the spot by an angle with the gyro heading: the walking gait with v = 0 and w from the
                heading error, stopping early by the predicted coast, then a short correction if still off.
    yaw_rate    world-frame heading rate from the gyro (the firmware integrates this for `heading`).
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


def yaw_rate(gyro, roll, pitch):
    """World-frame heading rate from the body gyro (ZYX Euler kinematics). Integrating gyro z alone under-reads a turn
    while the body rocks side to side, which made 90 deg turns land 10-15 deg long."""
    return (gyro[1] * math.sin(roll) + gyro[2] * math.cos(roll)) / max(0.5, math.cos(pitch))


class Turner:
    """Turn on the spot by an angle. Stops when the predicted coast (coast seconds at the measured turn rate) would
    carry the heading to the target, waits `settle` s for the gait to fade, then corrects if still more than `tol` off
    (at most `tries` times)."""

    def __init__(self, lead=0.03, coast=0.5, tol=0.07, settle=1.2, tries=2, w_min=0.35, w_max=0.8, gain=1.5,
                 timeout=15.0):
        self.lead, self.coast, self.tol, self.settle, self.tries = lead, coast, tol, settle, tries
        self.w_min, self.w_max, self.gain, self.timeout = w_min, w_max, gain, timeout
        self.on = False

    def start(self, angle, heading):
        self.target = heading + angle
        self.t, self.wait, self.rate, self.h_last = 0.0, 0.0, 0.0, heading
        self.left, self.turning, self.on = self.tries, True, True

    def step(self, dt, heading):
        """Returns the gait turn command w; sets on = False when done (w is then 0)."""
        if not self.on:
            return 0.0
        self.t += dt
        self.rate += 0.2 * ((heading - self.h_last) / dt - self.rate)
        self.h_last = heading
        err = self.target - heading
        if self.t > self.timeout:
            self.on = False
            return 0.0
        if self.turning:
            sgn = 1.0 if err > 0 else -1.0
            if abs(err) - self.coast * self.rate * sgn < self.lead:
                self.turning, self.wait = False, 0.0
                return 0.0
            return sgn * max(self.w_min, min(self.w_max, self.gain * abs(err)))
        self.wait += dt
        if self.wait >= self.settle - 1e-4:
            if abs(err) > self.tol and self.left > 0:
                self.left -= 1
                self.turning = True
            else:
                self.on = False
        return 0.0
