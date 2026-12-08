"""The complete GazeMate robot as one CAD model: every printed part plus every bought part (servos, horns, boards,
sensors, camera, breadboard, capacitors, foot pads), each placed where it sits on the real robot.

    python cad/full_robot.py
Writes, for v3.1 and Biped+:
    cad/full/gazemate_<robot>_full.stl   one mesh of the whole robot (for slicers, viewers, renders)
    cad/full/gazemate_<robot>_full.glb   the same, with a named, coloured node per part (Blender, three.js, Windows 3D Viewer)
    cad/full/gazemate_<robot>_bom.json   every part in the model with its group, colour and source
and docs/blueprint/full-robot.html, a holographic 3D viewer with both robots embedded.

Bought parts are modelled as simple solids at datasheet size: they are for fit and looks, not for printing.
Units mm; x forward, y left, z up; the soles stand on z = 0.
"""
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix as rot, translation_matrix as tr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gazemate_cad as G  # noqa: E402

OUT = HERE / "full"
VIEWER = HERE.parent / "docs" / "blueprint" / "full-robot.html"

COL = dict(printed=(58, 66, 78), servo=(30, 92, 200), horn=(240, 240, 236), pcb_blue=(28, 70, 150), pcb_green=(20, 110, 60),
           pcb_purple=(110, 50, 150), esp=(25, 25, 28), metal=(190, 192, 196), lens=(10, 10, 12), bread=(238, 238, 232),
           cap=(30, 30, 34), pad=(236, 120, 150), header=(20, 20, 20), wire_red=(200, 40, 40), wire_blk=(30, 30, 30))


def B(ext, at=(0, 0, 0)):
    return G._b(ext, at)


def C(r, h, at=(0, 0, 0), axis="z"):
    return G._cyl(r, h, at, axis)


class Robot:
    def __init__(self):
        self.parts = []          # (name, group, colour, mesh, source)

    def add(self, name, group, colour, mesh, T=None, source="bought"):
        m = mesh.copy()
        if T is not None:
            m.apply_transform(T)
        self.parts.append((name, group, colour, m, source))


# ---------------------------------------------------------------- bought parts (datasheet sizes)
def sg90(shaft_axis="-z"):
    """SG90 with its output shaft at the origin pointing along `shaft_axis`; body, ears, shaft boss, spline."""
    ox = -G.SG_SHAFT_X
    body = B((G.SG_L, G.SG_W, G.SG_H), (ox, 0, -G.SG_H / 2))
    ears = B((G.SG_EAR_L, G.SG_W, G.SG_EAR_T), (ox, 0, -(G.SG_H - G.SG_EAR_Z) - G.SG_EAR_T / 2))
    boss = C(5.9, 4.0, (0, 0, 2.0))
    spline = C(2.4, 3.2, (0, 0, 5.6))
    m = G.U(body, ears, boss, spline)
    m.apply_transform(rot(math.pi, (1, 0, 0)))            # built shaft-up; flip so the shaft points -z
    return m if shaft_axis == "-z" else _orient(m, shaft_axis)


def _orient(m, axis):
    m = m.copy()
    R = {"+z": rot(math.pi, (1, 0, 0)), "+x": rot(-math.pi / 2, (0, 1, 0)), "-x": rot(math.pi / 2, (0, 1, 0)),
         "+y": rot(math.pi / 2, (1, 0, 0)), "-y": rot(-math.pi / 2, (1, 0, 0))}[axis]
    m.apply_transform(R)
    return m


def horn(length=16):
    """Single-arm servo horn, lying in the xy plane at z = 0, hub at the origin, arm along +x."""
    return G.U(C(3.6, 2.2, (0, 0, 0)), B((length, 4.5, 1.6), (length / 2, 0, 0)))


def board(w, d, t, colour_hint=None, holes=()):
    return B((w, d, t), (0, 0, t / 2))


def pca9685():
    m = G.U(B((62.5, 25.4, 1.6), (0, 0, 0.8)),
            *[B((2.5, 20, 8.5), (x, 0, 1.6 + 4.25)) for x in np.linspace(-24, 24, 4)],     # 4 servo header blocks of 4
            B((10, 8, 9), (27, 0, 6)))                                                    # V+ screw terminal
    return m


def mpu6050():
    return G.U(B((21, 16, 1.6), (0, 0, 0.8)), B((4, 4, 1), (0, 0, 2.1)), B((2.5, 14, 8.5), (-9, 0, 5.8)))


def vl53l0x():
    return G.U(B((25, 13, 1.6), (0, 0, 0.8)), B((4.4, 2.4, 1), (0, 0, 2.1)), B((2.5, 12, 8.5), (-10, 0, -4.25)))


def esp32cam():
    pcb = B((27, 40.5, 1.6), (0, 0, 0.8))
    shield = B((17, 26, 3.2), (0, -6, 3.2))
    cam = B((8.5, 8.5, 5.0), (0, 9, 4.1))
    lens = C(4.0, 4.0, (0, 9, 8.6))
    sd = B((15, 15, 2.2), (0, -12, -1.1))
    return G.U(pcb, shield, cam, sd), lens


def breadboard():
    m = B((46, 35, 8.5), (0, 0, 4.25))
    holes = [B((1.0, 1.0, 3), (x, y, 8.5)) for x in np.arange(-20, 21, 5.08) for y in (-10, -5, 5, 10)]
    return G.D(m, *holes)


def capacitor():
    return G.U(C(5.0, 16, (0, 0, 8)), C(0.4, 4, (-1.5, 0, -2)), C(0.4, 4, (1.5, 0, -2)))


# ---------------------------------------------------------------- the robot
def build(plus):
    P = G.parts(plus)
    R = Robot()
    hz = G.HIP_Z + (G.KNEE_EXTRA if plus else 0)
    floor_z = hz + 3.0                                  # underside of the hip frame, just above the hip horns
    deck_z = floor_z + G.BOX_H
    sx = G.SG_SHAFT_X                                   # hip shaft x in the frame

    # body
    R.add("01 Hip frame", "body", COL["printed"], P["01_hip_box"], tr((0, 0, floor_z)), "printed")
    R.add("02 Electronics deck", "deck", COL["printed"], P["02_deck"], tr((0, 0, deck_z)), "printed")
    for s, side in ((1, "left"), (-1, "right")):
        y = s * G.TRACK
        R.add(f"Hip servo ({side})", "body", COL["servo"], sg90("-z"), tr((sx, y, floor_z + 0.2)))
        R.add(f"Hip horn ({side})", "legs", COL["horn"], horn(), tr((sx, y, floor_z - 1.4)) @ rot(0, (0, 0, 1)))

    # deck electronics
    R.add("PCA9685 servo driver", "deck", COL["pcb_blue"], pca9685(), tr((2, 16, deck_z + 4.6)))
    R.add("MPU6050 IMU (arrows forward)", "deck", COL["pcb_blue"], mpu6050(), tr((20, -15, deck_z + 4.6)))
    R.add("Mini breadboard (power rows)", "deck", COL["bread"], breadboard(), tr((-14, -14, deck_z + 1.6)))
    for k, (x, y) in enumerate(((-30, -26), (-22, -26))):
        R.add(f"1000 uF capacitor {k + 1}", "deck", COL["cap"], capacitor(), tr((x, y, deck_z + 10.1)))
    R.add("DC screw terminal (tether in)", "deck", COL["pcb_green"], G.U(B((10, 15, 10), (0, 0, 5))), tr((-32, 12, deck_z + 1.6)))

    # head: printed wedge + ESP32-CAM on its 25-degree face
    hx = G.BOX_L / 2 - 14
    R.add("07 Head mount (25 deg)", "head", COL["printed"], P["07_head_mount"], tr((hx, 0, deck_z + 1.6)), "printed")
    esp, lens = esp32cam()
    face = tr((hx, 0, deck_z + 1.6)) @ tr((6, 0, 0)) @ rot(math.radians(G.CAM_TILT), (0, 1, 0), (0, 0, 3)) @ \
        tr((1.0, 0, 17)) @ rot(math.pi / 2, (0, 1, 0)) @ rot(math.pi / 2, (0, 0, 1))
    R.add("ESP32-CAM (brain + camera)", "head", COL["esp"], esp, face)
    R.add("OV2640 camera lens", "head", COL["lens"], lens, face)

    # distance sensor hanging under the front of the frame, looking 45 degrees down
    tof_T = tr((G.BOX_L / 2 - 8, 0, floor_z)) @ rot(math.pi, (1, 0, 0))
    R.add("08 Distance-sensor mount (45 deg)", "head", COL["printed"], P["08_tof_mount"], tof_T, "printed")
    R.add("VL53L0X distance sensor", "head", COL["pcb_purple"], vl53l0x(),
          tof_T @ rot(math.radians(G.TOF_TILT), (0, 1, 0), (0, 0, 0)) @ tr((2, 0, 10)) @ rot(math.pi / 2, (0, 1, 0)))

    # legs and feet
    for s, side, foot in ((1, "left", "03_foot_L"), (-1, "right", "04_foot_R")):
        y = s * G.TRACK
        R.add(f"{'03' if s > 0 else '04'} Foot ({side})", "legs", COL["printed"], P[foot], tr((0, y, 0)), "printed")
        for x in (-16, 16):
            R.add(f"Eraser pad ({side}, {'heel' if x < 0 else 'toe'})", "legs", COL["pad"], B((17.4, G.FOOT_W - 6.6, 1.2)),
                  tr((x, y, 0.1)), "cut from an eraser")
        cx, cy = -4.0, y - s * 5.5
        ank = sg90("+x")
        R.add(f"Ankle servo ({side})", "legs", COL["servo"], ank, tr((cx + G.SG_H / 2 + 0.5, cy + s * (G.SG_W / 2 - 5.9) * 0, G.ANKLE_Z)))
        lx = sx + 8                                       # leg plane, just in front of the hip shaft, on the horn arm
        R.add(f"Ankle horn ({side})", "legs", COL["horn"], horn(14), tr((cx + G.SG_H / 2 + 6.5, cy, G.ANKLE_Z)) @ rot(math.pi / 2, (0, 1, 0)) @ rot(math.pi / 2, (0, 0, 1)))
        if plus:
            k = (hz + G.ANKLE_Z) / 2
            seg = P["05_thigh_L"].extents[2] - 10
            R.add(f"05 Thigh ({side})", "legs", COL["printed"], P["05_thigh_L"], tr((lx, y + s * 1.6, k + 8)), "printed")
            R.add(f"06 Shin ({side})", "legs", COL["printed"], P["06_shin_L"], tr((lx, y + s * 1.6, G.ANKLE_Z + 4)), "printed")
            R.add(f"09 Knee bracket ({side})", "legs", COL["printed"], P[f"09_knee_bracket_{'L' if s > 0 else 'R'}"],
                  tr((lx, y - s * 6, k - 6)), "printed")
            R.add(f"Knee servo ({side})", "legs", COL["servo"], sg90("+y" if s > 0 else "-y"), tr((lx, y + s * 2, k)))
        else:
            R.add(f"05 Leg strut ({side})", "legs", COL["printed"], P[f"05_strut_{'L' if s > 0 else 'R'}"],
                  tr((lx, y + s * 1.6, G.ANKLE_Z + 6)), "printed")
    return R


def export(R, tag):
    OUT.mkdir(exist_ok=True)
    scene = trimesh.Scene()
    meshes, bom = [], []
    for i, (name, group, colour, m, source) in enumerate(R.parts):
        m = m.copy()
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile([*colour, 255], (len(m.faces), 1)))
        node = f"{i:02d}|{group}|{name}"
        scene.add_geometry(m, node_name=node, geom_name=node)
        meshes.append(m)
        bom.append(dict(part=name, group=group, source=source, colour="#%02x%02x%02x" % colour,
                        size_mm=[round(float(v), 1) for v in m.extents]))
    full = trimesh.util.concatenate(meshes)
    full.export(OUT / f"gazemate_{tag}_full.stl")
    glb = OUT / f"gazemate_{tag}_full.glb"
    scene.export(glb)
    lo, hi = full.bounds
    (OUT / f"gazemate_{tag}_bom.json").write_text(json.dumps(dict(robot=tag, size_mm=[round(float(v), 1) for v in hi - lo],
                                                                    parts=bom), indent=1))
    print(f"{tag}: {len(bom)} parts, {hi[0] - lo[0]:.0f} x {hi[1] - lo[1]:.0f} x {hi[2] - lo[2]:.0f} mm, glb {glb.stat().st_size // 1024} KB")
    return glb, bom, (hi - lo)


def main():
    data = {}
    for plus, tag in ((False, "v3.1"), (True, "biped_plus")):
        glb, bom, size = export(build(plus), tag)
        data[tag] = dict(glb=base64.b64encode(glb.read_bytes()).decode(), size=[round(float(v)) for v in size],
                         parts=len(bom), bom=bom)
    tpl = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    VIEWER.write_text(tpl.replace("/*__MODELS__*/null", json.dumps(data)), encoding="utf-8")
    print("viewer:", VIEWER)


if __name__ == "__main__":
    main()
