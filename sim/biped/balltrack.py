"""Where the ball is on the desk and how fast it rolls, from the camera blob, the gyro heading and the robot's own steps.

The firmware runs the same maths (firmware/gazemate_walker/balltrack.h). Four brain inputs: ball position ahead / left
(in units of 0.5 m) and ball velocity ahead / left (in units of 0.1 m/s). All zero while no ball track is known.
"""
import math

N = 11        # camera frames kept: 1 s at 10 Hz
HOLD = 25     # keep predicting this many ticks after the ball was last seen


def _clip(x):
    return max(-2.0, min(2.0, x))


class BallTrack:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tick, self.pts, self.fit_tick = 0, [], -1000
        self.ex = self.ey = self.fx = self.fy = self.vx = self.vy = 0.0

    def step(self, bearing, vis, size, heading, speed, half_view):
        """bearing: rad, + = right of straight ahead. half_view: what an apparent size of 1 means (WIDE_V, or tan for the
        normal lens). speed: gait.v * gait.act (0..1)."""
        c, s = math.cos(heading), math.sin(heading)
        self.tick += 1
        adv = 0.0035 * max(0.0, speed)                              # 3.5 cm/s at full stride
        self.ex += adv * c
        self.ey += adv * s
        self.pts = [p for p in self.pts if self.tick - p[0] < N]
        if vis:
            r = 0.025 / max(size, 1e-3) / half_view                 # 5 cm ball: apparent size -> distance
            r = math.sqrt(max(r * r - 0.01, 1e-4))                  # the lens is 10 cm above the ball's centre
            b = heading - bearing
            self.pts.append((self.tick, self.ex + 0.047 * c + r * math.cos(b), self.ey + 0.047 * s + r * math.sin(b)))
            if len(self.pts) >= 4:
                self._fit()
        age = self.tick - self.fit_tick
        if age > HOLD:
            return [0.0] * 4
        dx, dy = self.fx + self.vx * age * 0.1 - self.ex, self.fy + self.vy * age * 0.1 - self.ey
        return [_clip((c * dx + s * dy) / 0.5), _clip((-s * dx + c * dy) / 0.5),
                _clip((c * self.vx + s * self.vy) / 0.1), _clip((-s * self.vx + c * self.vy) / 0.1)]

    def _fit(self):                                                 # straight line through the last second of sightings
        n = len(self.pts)
        t = [(p[0] - self.tick) * 0.1 for p in self.pts]
        mt, mx, my = sum(t) / n, sum(p[1] for p in self.pts) / n, sum(p[2] for p in self.pts) / n
        stt = sum((a - mt) ** 2 for a in t)
        self.vx = sum((a - mt) * (p[1] - mx) for a, p in zip(t, self.pts)) / stt
        self.vy = sum((a - mt) * (p[2] - my) for a, p in zip(t, self.pts)) / stt
        self.fx, self.fy, self.fit_tick = mx - self.vx * mt, my - self.vy * mt, self.tick
