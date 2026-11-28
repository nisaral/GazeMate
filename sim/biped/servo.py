"""SG90 non-idealities layered on top of MuJoCo's position actuators.

    speed    : no-load ~0.1 s / 60 deg  ->  ~10 rad/s slew limit on the target
    deadband : ~5 us of a 1000 us span  ->  ~0.5 deg; small target changes are ignored
    backlash : 1-3 deg of gear play, modelled as a play (hysteresis) operator on the target
    offset   : horn spline + pot error. ~+-3 deg raw; the firmware trims it at assembly (hip_off/ankle_off),
               leaving ~+-1 deg residual, which is the default here. Use offset_deg=3 for an untrimmed robot.
Torque limit and stiffness live in the MJCF actuator (model.py: kp, torque).
"""
import math


class ServoBank:
    def __init__(self, n=4, speed=10.5, deadband=math.radians(0.5), backlash=math.radians(2.0)):
        self.n = n
        self.speed = speed
        self.deadband = deadband
        self.backlash = [backlash] * n
        self.offset = [0.0] * n
        self.reset([0.0] * n)

    def randomize(self, rng, backlash_deg=(0.5, 3.0), offset_deg=1.0, speed=(8.0, 11.0)):
        self.backlash = [math.radians(rng.uniform(*backlash_deg)) for _ in range(self.n)]
        self.offset = [math.radians(rng.uniform(-offset_deg, offset_deg)) for _ in range(self.n)]
        self.speed = float(rng.uniform(*speed))

    def reset(self, q):
        self.cmd = list(q)      # last accepted command (after deadband)
        self.slew = list(q)     # speed-limited target
        self.out = list(q)      # after gear play

    def apply(self, targets, dt):
        step = self.speed * dt
        for i, t in enumerate(targets):
            if abs(t - self.cmd[i]) > self.deadband:
                self.cmd[i] = t
            d = self.cmd[i] - self.slew[i]
            self.slew[i] += max(-step, min(step, d))
            b = self.backlash[i] / 2
            self.out[i] = min(max(self.out[i], self.slew[i] - b), self.slew[i] + b)
        return [o + off for o, off in zip(self.out, self.offset)]
