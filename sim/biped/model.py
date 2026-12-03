"""Parametric MJCF for the GazeMate v3.1 desk biped (docs/biped_plan.md).

Frame: x forward, y left, z up, metres, kilograms. The desk top is at z = DESK_H.

Bodies:
    torso   free joint. Hip box, deck electronics, kit bracket + ESP32-CAM head, tail parts.
    strut_L / strut_R   hip yaw hinge (z) at the hip horn; 4.5 cm ice-cream stick.
    foot_L  / foot_R    ankle roll hinge (x) 1 cm above the sole; ankle SG90 + 3.2 x 5.6 cm foot.

Sensors (named like the real parts):
    imu_quat, imu_gyro, imu_acc   MPU6050 on the deck
    tof                           VL53L0X rangefinder, 45 deg down, 6.6 cm above the desk
    camera "eye"                  OV2640, 25 deg down

`build_xml(p, world)` takes a dict that overrides DEFAULTS, so env domain randomisation and
calibration (from_params) only change numbers, never the code. `world` comes from worlds.build()
(desk, study_table, bed, steps, rough); robot geoms are in geom group 1, world geoms in group 0.

Physics notes (what each number stands for):
    SG90 stall torque 0.15 N m (datasheet 1.8 kg cm at 4.8 V; clones measure 1.2-1.6), no-load speed
    0.1 s / 60 deg = 10.5 rad/s. A DC servo's torque falls linearly with speed (back-EMF): when the
    position error saturates the drive, torque = stall - (stall / w_noload) * w. That is a P-servo with a
    force clamp plus joint damping of stall / w_noload = 0.014 N m s/rad, which is what is used here.
    Foot contact uses condim 4: sliding plus torsional friction, which the hip-twist gait relies on to keep
    the planted foot from spinning. MuJoCo takes the larger friction of the two touching geoms, so the
    sole is set low and each surface carries the rubber-on-that-surface value (worlds.MAT).
    Camera: OV2640 kit lens ~66 deg diagonal -> ~41 deg vertical at 4:3.
"""
import math

DESK_H = 0.75

DEFAULTS = dict(
    # geometry (from the blueprint)
    track=0.026,          # hip axis y offset (5.2 cm between hips)
    hip_z=0.0575,         # hip horn height above the sole
    ankle_z=0.010,        # ankle axis height above the sole
    foot_len=0.056, foot_w=0.032, foot_x=0.002,
    # masses
    torso_mass=0.114, strut_mass=0.003, foot_mass=0.015,
    head_mass=0.032,      # part of torso_mass: bracket + plate + ESP32-CAM, high and forward
    # SG90 model: position servo, ~0.15 N m stall, P-gain that reaches stall at ~10 deg error
    kp=0.9, torque=0.15, damping=0.014, armature=3e-5,
    hip_range=0.9, ankle_range=0.7,
    # contact
    friction=0.8,
    # desk
    desk_x=0.72, desk_y=0.44,
    cam_fovy=41.0, cam_tilt_deg=25.0, tof_tilt_deg=45.0,
    knees=False,          # Biped+ (v3.2): an SG90 knee (pitch) halfway down each leg, +2 servos (~Rs 150), PCA9685 ch 4-5
    knee_range=0.8,
    tof_grid=False,       # True: VL53L5CX 8x8 multizone ToF (45 x 45 deg FoV) at the front, in addition to the centre beam
    timestep=0.001,
)


def _f(*v):
    return " ".join(f"{x:.6g}" for x in v)


def build_xml(p=None, world=None):
    q = dict(DEFAULTS)
    q.update(p or {})
    if world is None:
        import worlds as W
        world = W.build("desk", params=q)
    wb = world["b"]
    spawn_z = world["top"]
    t, hz, az = q["track"], q["hip_z"], q["ankle_z"]
    hl, hw = q["foot_len"] / 2, q["foot_w"] / 2
    # torso mass split: hip box (incl. 2 hip servos), deck electronics, head, tail (terminal, breadboard, caps)
    head = q["head_mass"]
    rest = q["torso_mass"] - head
    m_box, m_deck, m_tail = 0.45 * rest, 0.22 * rest, 0.33 * rest
    ct, st = math.cos(math.radians(q["cam_tilt_deg"])), math.sin(math.radians(q["cam_tilt_deg"]))
    tt = math.radians(q["tof_tilt_deg"])
    grid_sites = grid_sensors = ""
    if q["tof_grid"]:                       # zone centres spaced 45/8 deg; rows tilt about y, columns about z
        gs, gr = [], []
        for zr in range(8):                 # (zr, zc, z_el, z_az: don't reuse az/hz, they are the leg geometry)
            for zc in range(8):
                z_el = tt + math.radians((zr - 3.5) * 45 / 8)       # down-angle of this zone row
                z_az = math.radians((zc - 3.5) * 45 / 8)            # sideways angle (+ = left)
                zd = (math.cos(z_el) * math.cos(z_az), math.cos(z_el) * math.sin(z_az), -math.sin(z_el))
                gs.append(f'<site name="tg{zr}{zc}" pos="0.031 0 0.068" zaxis="{_f(*zd)}" size="0.001"/>')
                gr.append(f'<rangefinder name="tg{zr}{zc}" site="tg{zr}{zc}" cutoff="2.0"/>')
        grid_sites, grid_sensors = "\n      ".join(gs), "\n    ".join(gr)

    def foot(side, s, dz):
        return f"""
        <body name="foot_{side}" pos="{_f(0, 0, dz)}">
          <joint name="ankle_{side}" type="hinge" axis="1 0 0" range="{_f(-q['ankle_range'], q['ankle_range'])}"
                 damping="{q['damping']}" armature="{q['armature']}"/>
          <geom name="ankle_servo_{side}" type="box" size="0.01125 0.01135 0.0061" pos="{_f(-0.004, -s * 0.0055, 0)}"
                mass="0.009" rgba=".17 .44 .84 1"/>
          <geom name="sole_{side}" type="box" size="{_f(hl, hw, 0.002)}" pos="{_f(q['foot_x'], 0, -az + 0.002)}"
                mass="{q['foot_mass'] - 0.009:.5f}" condim="4" friction="0.1 0.001 0.0001" rgba=".85 .72 .54 1"/>
          <site name="sole_{side}" pos="{_f(q['foot_x'], 0, -az)}" size="0.002"/>
        </body>"""

    def leg_knee(side, s):
        """Biped+: hip yaw -> thigh stick -> knee pitch servo (horizontal axis, sideways) -> shin stick -> ankle roll.
        The leg is 1.2 cm longer to fit the servo body, so hip_z grows by that much."""
        y = s * t
        L = hz + 0.012 - az                       # hip to ankle
        k = L / 2                                 # knee halfway
        return f"""
      <body name="strut_{side}" pos="{_f(0, y, hz + 0.012)}">
        <joint name="hip_{side}" type="hinge" axis="0 0 1" range="{_f(-q['hip_range'], q['hip_range'])}"
               damping="{q['damping']}" armature="{q['armature']}"/>
        <geom name="horn_{side}" type="box" size="0.0025 0.008 0.001" pos="0.0045 0 0" mass="0.0005" rgba=".95 .95 .95 1"/>
        <geom name="stick_{side}" type="box" size="0.00125 0.005 {k / 2:.5f}" pos="0.0115 0 {-k / 2:.5f}"
              mass="0.0015" rgba=".85 .72 .54 1"/>
        <body name="shin_{side}" pos="{_f(0.0115, 0, -k)}">
          <joint name="knee_{side}" type="hinge" axis="0 1 0" range="{_f(-q['knee_range'], q['knee_range'])}"
                 damping="{q['damping']}" armature="{q['armature']}"/>
          <geom name="knee_servo_{side}" type="box" size="0.0061 0.01135 0.01125" pos="{_f(0, s * 0.006, 0)}" mass="0.009" rgba=".17 .44 .84 1"/>
          <geom name="shin_{side}" type="box" size="0.00125 0.005 {k / 2:.5f}" pos="0 0 {-k / 2:.5f}" mass="0.0015" rgba=".85 .72 .54 1"/>
          {foot(side, s, -k).replace(chr(10) + "        ", chr(10) + "          ").replace('pos="0 0 ', 'pos="-0.0115 0 ', 1)}
        </body>
      </body>"""

    def leg(side, s):
        if q["knees"]:
            return leg_knee(side, s)
        y = s * t
        # ankle servo sits towards the inside of the foot (s = +1 left, -1 right)
        return f"""
      <body name="strut_{side}" pos="{_f(0, y, hz)}">
        <joint name="hip_{side}" type="hinge" axis="0 0 1" range="{_f(-q['hip_range'], q['hip_range'])}"
               damping="{q['damping']}" armature="{q['armature']}"/>
        <geom name="horn_{side}" type="box" size="0.0025 0.008 0.001" pos="0.0045 0 0" mass="0.0005" rgba=".95 .95 .95 1"/>
        <geom name="stick_{side}" type="box" size="0.00125 0.005 0.023" pos="0.0115 0 {-(hz - az) / 2:.5f}"
              mass="{q['strut_mass'] - 0.0005:.5f}" rgba=".85 .72 .54 1"/>
        <body name="foot_{side}" pos="{_f(0, 0, -(hz - az))}">
          <joint name="ankle_{side}" type="hinge" axis="1 0 0" range="{_f(-q['ankle_range'], q['ankle_range'])}"
                 damping="{q['damping']}" armature="{q['armature']}"/>
          <geom name="ankle_servo_{side}" type="box" size="0.01125 0.01135 0.0061" pos="{_f(-0.004, -s * 0.0055, 0)}"
                mass="0.009" rgba=".17 .44 .84 1"/>
          <geom name="sole_{side}" type="box" size="{_f(hl, hw, 0.002)}" pos="{_f(q['foot_x'], 0, -az + 0.002)}"
                mass="{q['foot_mass'] - 0.009:.5f}" condim="4" friction="0.1 0.001 0.0001" rgba=".85 .72 .54 1"/>
          <site name="sole_{side}" pos="{_f(q['foot_x'], 0, -az)}" size="0.002"/>
        </body>
      </body>"""

    knee_act = "" if not q["knees"] else "".join(
        f'<position name="knee_{sd}" joint="knee_{sd}" kp="{q["kp"]}" forcerange="{_f(-q["torque"], q["torque"])}" '
        f'ctrlrange="{_f(-q["knee_range"], q["knee_range"])}"/>' for sd in "LR")
    return f"""<mujoco model="gazemate_biped">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{q['timestep']}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <geom contype="1" conaffinity="0" condim="3" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <default class="robot"><geom group="1"/></default>
  </default>
  <visual><global offwidth="640" offheight="480"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".93 .91 .87" rgb2=".55 .58 .62" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .88 .9" rgb2=".78 .8 .83" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
    <texture name="wood" type="2d" builtin="flat" rgb1=".79 .65 .49" width="64" height="64" random="0.08" mark="random" markrgb=".7 .56 .4"/>
    <material name="wood" texture="wood" texrepeat="6 4"/>
    {chr(10).join("    " + a for a in wb.assets)}
  </asset>
  <worldbody>
    <light pos="0.4 -0.6 2.2" dir="-0.2 0.3 -1" diffuse=".8 .8 .8"/>
    <light pos="-0.6 0.4 1.8" dir="0.3 -0.2 -1" diffuse=".35 .35 .35"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" contype="0" conaffinity="1" friction="0.6 0.006 0.0001"/>
    {chr(10).join("    " + g for g in wb.body)}
    <camera name="overhead" pos="0 0 {spawn_z + 0.9:.3f}" xyaxes="1 0 0 0 1 0" fovy="45"/>

    <body name="torso" pos="{_f(0, 0, spawn_z)}" childclass="robot">
      <freejoint name="root"/>
      <geom name="hipbox" type="box" size="0.038 0.027 0.017" pos="0 0 0.075" mass="{m_box:.5f}" rgba=".91 .89 .82 1"/>
      <geom name="deck" type="box" size="0.0125 0.031 0.004" pos="-0.0135 0 0.094" mass="{m_deck:.5f}" rgba=".12 .31 .66 1"/>
      <geom name="tail" type="box" size="0.005 0.023 0.017" pos="-0.032 0 0.074" mass="{m_tail:.5f}" rgba=".95 .95 .93 1"/>
      <geom name="head" type="box" size="0.012 0.018 0.023" pos="0.016 0 0.118" mass="{head:.5f}" rgba=".11 .16 .14 1"/>
      <geom name="tof_board" type="box" size="0.009 0.0065 0.00075" pos="0.029 0 0.066" euler="0 {-tt:.4f} 0" mass="0.0005" rgba=".35 .25 .63 1" contype="0"/>
      <site name="imu" pos="0.0155 0.0275 0.0905" size="0.003"/>
      <site name="tof" pos="0.030 0 0.066" zaxis="{_f(math.cos(tt), 0, -math.sin(tt))}" size="0.002"/>
      {grid_sites}
      <camera name="eye" pos="0.047 0 0.126" xyaxes="{_f(0, -1, 0, st, 0, ct)}" fovy="{q['cam_fovy']}"/>
      <camera name="chase" pos="-0.32 -0.22 0.22" xyaxes="0.57 -0.82 0 0.34 0.24 0.91" mode="trackcom" fovy="40"/>
      {leg('L', 1)}
      {leg('R', -1)}
    </body>
    {chr(10).join("    " + g for g in getattr(wb, "after", []))}
  </worldbody>
  <contact>
    <exclude body1="torso" body2="strut_L"/><exclude body1="torso" body2="strut_R"/>
  </contact>
  <actuator>
    <position name="hip_L" joint="hip_L" kp="{q['kp']}" forcerange="{_f(-q['torque'], q['torque'])}" ctrlrange="{_f(-q['hip_range'], q['hip_range'])}"/>
    <position name="hip_R" joint="hip_R" kp="{q['kp']}" forcerange="{_f(-q['torque'], q['torque'])}" ctrlrange="{_f(-q['hip_range'], q['hip_range'])}"/>
    <position name="ankle_L" joint="ankle_L" kp="{q['kp']}" forcerange="{_f(-q['torque'], q['torque'])}" ctrlrange="{_f(-q['ankle_range'], q['ankle_range'])}"/>
    <position name="ankle_R" joint="ankle_R" kp="{q['kp']}" forcerange="{_f(-q['torque'], q['torque'])}" ctrlrange="{_f(-q['ankle_range'], q['ankle_range'])}"/>
    {knee_act}
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
    <rangefinder name="tof" site="tof" cutoff="2.0"/>
    {grid_sensors}
    <jointpos name="q_hip_L" joint="hip_L"/><jointpos name="q_hip_R" joint="hip_R"/>
    <jointpos name="q_ankle_L" joint="ankle_L"/><jointpos name="q_ankle_R" joint="ankle_R"/>
    <actuatorfrc name="f_hip_L" actuator="hip_L"/><actuatorfrc name="f_hip_R" actuator="hip_R"/>
    <actuatorfrc name="f_ankle_L" actuator="ankle_L"/><actuatorfrc name="f_ankle_R" actuator="ankle_R"/>
  </sensor>
</mujoco>
"""


def load(p=None, world=None):
    import mujoco
    return mujoco.MjModel.from_xml_string(build_xml(p, world))


if __name__ == "__main__":
    import mujoco
    import numpy as np
    m = load()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"total mass {sum(m.body_mass) * 1000:.1f} g, bodies {m.nbody}, dofs {m.nv}")
    for _ in range(2000):
        mujoco.mj_step(m, d)
    z = d.qpos[2] - DESK_H
    print(f"after 2 s standing: torso z offset {z * 1000:.2f} mm, tof {d.sensor('tof').data[0] * 100:.1f} cm, "
          f"quat {np.round(d.qpos[3:7], 4)}")
