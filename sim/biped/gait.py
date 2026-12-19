"""Gait engine + reflexes for the GazeMate biped.

This is the reference for the ESP32 firmware: plain arithmetic, no numpy tricks, so it ports to
C++ line by line. The sim env and the real robot run the same logic.

Shift-and-twist gait, four oscillators sharing one phase phi:
    ankle_i = s_a_i * ankle_amp * act * sin(phi + ankle_phase) + ankle_off_i   (tilts the weight onto one foot)
    hip_i   = s_h_i * A_i       * act * sin(phi)                                (swings the unloaded foot)
with A_L = hip_amp * (v + w), A_R = hip_amp * (v - w): the difference between the two hip
amplitudes turns the robot. `act` ramps in and out so it always starts and stops standing on both feet.

Reflexes (they run on the robot and never depend on Wi-Fi):
    edge  : VL53L0X reading > desk distance + tof_jump  ->  latched: forward speed clamped to 0 and the gait
            freezes to standing in ~0.15 s; turning/backing is allowed and clears the latch after 1 s on desk
    fall  : |roll| or |pitch| > fall_rad                 ->  limp (latched until upright for 1 s)
    hold  : no command for deadman_s                     ->  v = w = 0 (handled by the caller/firmware loop)
Joint order everywhere: [hip_L, hip_R, ankle_L, ankle_R].
"""
import math

STOP_V = 0.05         # commands this small count as "stopped": a network never outputs exactly 0, and the edge latch would never clear

GAIT_DEFAULTS = dict(
    period=0.9,          # s per full step cycle (two steps)
    hip_amp=0.35,        # rad
    ankle_amp=0.30,      # rad
    ankle_phase=-math.pi / 2,
    hip_sign=(1.0, 1.0),     # servo mounting signs
    ankle_sign=(1.0, 1.0),
    ankle_off=(0.0, 0.0),    # per-leg trim (calibration)
    hip_off=(0.0, 0.0),
    ramp=0.6,            # s to blend the gait in/out
    fall_rad=math.radians(35),
    tof_jump=0.04,       # m
    edge_clear_s=1.0,    # s of turning/backing with the desk in view before forward walking is allowed again
    edge_confirm=4,      # consecutive 50 Hz drop readings (80 ms) to latch: one dropout no longer freezes the robot
    edge_tilt=0.18,      # rad: when the body is tilted (shoved, stumbling) a single drop reading still latches at once
    knees=False,         # Biped+: also output knee_L, knee_R
    knee_crouch=0.15,    # rad of standing knee bend (lower centre of mass)
    knee_lift=0.25,      # rad extra bend on the unloaded leg during swing (foot clearance over cables / small steps)
    knee_side=1.0,       # which leg the swing lift goes to (+1 / -1, set by calibration)
    knee_lean=0.8,       # rad of knee per rad of body pitch: lean into a slope (IMU feedback, reflex level)
    freeze=0.15,         # s to settle to standing when the edge reflex stops the robot
)


class GaitEngine:
    def __init__(self, params=None):
        self.p = dict(GAIT_DEFAULTS)
        self.p.update(params or {})
        self.tof_desk = 0.0933    # replaced by calibrate() at power-up on the desk
        self.reset()

    def reset(self):
        self.phase = 0.0
        self.act = 0.0
        self.v = 0.0
        self.w = 0.0
        self.limp = False
        self.upright_t = 0.0
        self.edge = False
        self.clear_t = 0.0
        self.edge_events = 0
        self.drop_n = 0
        self.pitch_f = 0.0

    def calibrate(self, tof_samples):
        """Desk distance measured while standing still on the desk."""
        s = sorted(tof_samples)
        self.tof_desk = s[len(s) // 2]

    def step(self, dt, v, w, roll=0.0, pitch=0.0, tof=None):
        """One control tick. Returns 4 joint targets (rad), or None when limp."""
        p = self.p
        v = max(-1.0, min(1.0, v))
        w = max(-1.0, min(1.0, w))
        # --- fall reflex ---
        tilt = max(abs(roll), abs(pitch))
        if tilt > p["fall_rad"]:
            self.limp = True
            self.upright_t = 0.0
        elif self.limp:
            self.upright_t += dt
            if tilt < 0.15 and self.upright_t > 1.0 - 1e-4:
                self.limp = False
                self.act = 0.0
        if self.limp:
            return None
        # --- edge reflex ---
        # Latched: the hip twist swings the beam +-30 deg, so the raw "no desk" flag flickers. Once it fires,
        # forward walking stays blocked until the robot has turned or backed away with the desk in view for
        # edge_clear_s, and the gait freezes to standing fast instead of fading out over `ramp`.
        drop = tof is not None and tof > self.tof_desk + p["tof_jump"]
        self.drop_n = self.drop_n + 1 if drop else 0
        need = 1 if tilt > p["edge_tilt"] else p["edge_confirm"]   # freezing is also the balance save after a shove
        if self.drop_n >= need and not self.edge:
            self.edge_events += 1
            self.edge = True
            self.clear_t = 0.0
        elif self.edge:
            self.clear_t = self.clear_t + dt if (not drop and v <= STOP_V and (abs(w) > STOP_V or v < 0)) else 0.0
            if self.clear_t > p["edge_clear_s"] - 1e-4:       # tolerance keeps the C++ port tick-identical
                self.edge = False
        if self.edge and v > 0:
            v = 0.0
            self.v = min(self.v, 0.0)   # cut forward swing now
        # --- command blending: amplitudes change only through `act` and smoothed v, w ---
        target = min(1.0, abs(v) + abs(w))
        k = min(1.0, dt / (p["freeze"] if (self.edge and target < 0.01) else p["ramp"]))
        self.act += (target - self.act) * k
        if target > 0.01:            # keep the last direction while fading out
            n = max(1.0, abs(v) + abs(w))
            self.v += (v / n - self.v) * k
            self.w += (w / n - self.w) * k
        if self.act > 0.005:
            self.phase = (self.phase + 2 * math.pi * dt / p["period"]) % (2 * math.pi)
        a = self.act
        s_hip = math.sin(self.phase)
        s_ank = math.sin(self.phase + p["ankle_phase"])
        hl = p["hip_sign"][0] * p["hip_amp"] * (self.v + self.w) * a * s_hip + p["hip_off"][0]
        hr = p["hip_sign"][1] * p["hip_amp"] * (self.v - self.w) * a * s_hip + p["hip_off"][1]
        al = p["ankle_sign"][0] * p["ankle_amp"] * a * s_ank + p["ankle_off"][0]
        ar = p["ankle_sign"][1] * p["ankle_amp"] * a * s_ank + p["ankle_off"][1]
        if not p["knees"]:
            return [hl, hr, al, ar]
        self.pitch_f += (pitch - self.pitch_f) * min(1.0, dt / 0.3)          # low-pass: lean to the slope, not the wobble
        base = p["knee_crouch"] + max(-0.35, min(0.35, p["knee_lean"] * self.pitch_f))
        lift_l = p["knee_lift"] * a * max(0.0, -p["knee_side"] * s_ank)
        lift_r = p["knee_lift"] * a * max(0.0, p["knee_side"] * s_ank)
        return [hl, hr, al, ar, base + lift_l, base + lift_r]
