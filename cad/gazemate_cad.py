"""Parametric CAD for the GazeMate walker (v3.1, 4 servos) and Biped+ (v3.2, 6 servos).

Every printable part is built from the same dimensions the simulator uses (sim/biped/model.py), so a printed robot
matches the digital twin the brains were trained on. Printing is an alternative to the foam-board-and-sticks build:
about 45 g of PLA (roughly Rs 60-90 of filament), no extra electronics.

    python cad/gazemate_cad.py            # writes cad/stl/*.stl, cad/parts.json, cad/renders/*.png

Units: millimetres. Axes: x forward, y left, z up (same as the sim).
"""
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from trimesh.creation import box, cylinder

HERE = Path(__file__).resolve().parent
STL, REN = HERE / "stl", HERE / "renders"

# ---------------------------------------------------------------- dimensions (from sim/biped/model.py, metres -> mm)
TRACK = 26.0          # hip axis y offset: 52 mm between hip shafts
HIP_Z = 57.5          # hip horn height above the sole (v3.1)
KNEE_EXTRA = 12.0     # Biped+: leg is 12 mm longer to fit the knee servo
ANKLE_Z = 10.0        # ankle axis height above the sole
FOOT_L, FOOT_W = 56.0, 32.0
BOX_L, BOX_W, BOX_H = 76.0, 68.0, 30.0   # 68 wide (sim: 54): two SG90 bodies on shafts 52 mm apart need 64.6 mm
CAM_TILT, TOF_TILT = 25.0, 45.0
WALL, FLOOR = 1.2, 1.4   # 3 perimeters at 0.4 mm; PLA is stiff enough at this size

# SG90 micro servo (datasheet): body 22.8 x 12.2 x 22.7, ears 32.3 wide x 2.5 thick at 15.9 from the bottom,
# shaft 5.9 mm in from one end, ear screw holes 27.8 apart. CLR = print clearance.
SG_L, SG_W, SG_H = 22.8, 12.2, 22.7
SG_EAR_L, SG_EAR_Z, SG_EAR_T, SG_HOLES = 32.3, 15.9, 2.5, 27.8
SG_SHAFT_X = SG_L / 2 - 5.9
CLR = 0.4
HORN_HOLE = 2.2       # horn screw / M2 clearance


def _b(ext, at=(0, 0, 0)):
    m = box(extents=ext)
    m.apply_translation(at)
    return m


def _cyl(r, h, at=(0, 0, 0), axis="z"):
    m = cylinder(radius=r, height=h, sections=48)
    if axis == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    elif axis == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
    m.apply_translation(at)
    return m


def U(*ms):
    return trimesh.boolean.union(list(ms), engine="manifold")


def D(a, *ms):
    return trimesh.boolean.difference([a, *ms], engine="manifold")


def servo_collar(h, open_top=True):
    """A rectangular sleeve that holds an SG90 body, with ear seats and screw holes. Centred on the shaft axis in x,y;
    sits on z=0. The shaft points down (-z) through the floor below it."""
    ox = -SG_SHAFT_X                                  # body centre relative to the shaft
    outer = _b((SG_EAR_L + 2 * WALL, SG_W + CLR + 2 * WALL, h), (ox, 0, h / 2))
    inner = _b((SG_L + CLR, SG_W + CLR, h + 2), (ox, 0, h / 2))
    holes = [_cyl(0.9, h + 2, (ox + s * SG_HOLES / 2, 0, h / 2)) for s in (-1, 1)]   # self-tapping M2 pilot
    return D(outer, inner, *holes)


def strut_holes(length):
    """Horn screw pattern at both ends of a stick: centre screw + 2 horn-arm pins."""
    hs = []
    for z in (0.0, length):
        hs += [_cyl(HORN_HOLE / 2, 10, (0, 0, z), "y"), _cyl(0.7, 10, (0, 0, z + (6 if z == 0 else -6)), "y"),
               _cyl(0.7, 10, (0, 0, z + (10 if z == 0 else -10)), "y")]
    return hs


# ---------------------------------------------------------------- parts
def hip_box():
    """Open frame (lighter than a closed box): a windowed floor with both hip servos shaft-down through it, 52 mm
    apart, and four corner columns that carry the deck. The deck screws onto the columns and makes the frame rigid."""
    floor = _b((BOX_L, BOX_W, FLOOR), (0, 0, FLOOR / 2))
    rim = D(_b((BOX_L, BOX_W, 4), (0, 0, 2)), _b((BOX_L - 2 * WALL, BOX_W - 2 * WALL, 6), (0, 0, 3)))   # stiffening lip
    cols = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (BOX_L / 2 - 3), sy * (BOX_W / 2 - 3)
            cols.append(D(_b((6, 6, BOX_H), (cx, cy, BOX_H / 2)), _b((3.6, 3.6, BOX_H - 8), (cx, cy, (BOX_H - 8) / 2 - 1))))   # hollow
    m = U(floor, rim, *cols)
    cuts = []
    for s in (-1, 1):
        y = s * TRACK
        cuts.append(_cyl(6.2, 10, (SG_SHAFT_X, y, 0)))                               # shaft boss through the floor
    cuts += [_b((26, 36, 10), (0, 0, 0))] + [_b((16, 34, 10), (sx * 26, 0, 0)) for sx in (-1, 1)]   # floor windows
    cuts += [_b((50, 6, 10), (0, sy * 30, 0)) for sy in (-1, 1)]
    cuts += [_cyl(0.9, 12, (sx * (BOX_L / 2 - 3), sy * (BOX_W / 2 - 3), BOX_H - 5)) for sx in (-1, 1) for sy in (-1, 1)]
    cuts += [_cyl(0.9, 6, (BOX_L / 2 - 8, sy * 8, 0)) for sy in (-1, 1)]               # ToF mount screws, front
    collars = [servo_collar(6.0) for _ in (0, 1)]                                      # locating sleeves
    for c, s in zip(collars, (-1, 1)):
        c.apply_translation((SG_SHAFT_X, s * TRACK, FLOOR))
    return D(U(m, *collars), *cuts)


def deck():
    """Electronics deck: PCA9685 (55.9 x 19.05 mm holes), GY-521 MPU6050 centred, breadboard area at the back."""
    m = _b((BOX_L, BOX_W, 1.6), (0, 0, 0.8))
    holes = [_cyl(1.1, 6, (sx * (BOX_L / 2 - 3), sy * (BOX_W / 2 - 3), 1.2)) for sx in (-1, 1) for sy in (-1, 1)]
    holes += [_cyl(1.3, 6, (12 + sx * 55.9 / 2 - 12, 14 + sy * 19.05 / 2, 1.2)) for sx in (-1, 1) for sy in (-1, 1)]
    holes += [_cyl(1.6, 6, (sx * 7.6, -14, 1.2)) for sx in (-1, 1)]             # GY-521, arrows forward
    holes.append(_b((30, 8, 6), (-10, -2, 1.2)))                                # wire pass-through to the hip box
    holes += [_b((14, 16, 6), (x, 0, 1.2)) for x in (-28, 28)]                  # lightening windows
    holes += [_b((48, 14, 6), (0, sy * 24, 1.2)) for sy in (-1, 1)]
    m = D(m, *holes)
    ribs = [_b((BOX_L - 10, 1.6, 3), (0, sy * (BOX_W / 2 - 0.8), 3.1)) for sy in (-1, 1)]
    return U(m, *ribs)


def foot(side):
    """Sole plate with two eraser-pad recesses, and a cradle for the ankle servo lying flat, shaft forward. The ankle
    axis lands 10 mm above the sole, at the inner edge (as in the sim)."""
    s = 1 if side == "L" else -1
    sole = _b((FOOT_L, FOOT_W, 2.0), (0, 0, 1.0))
    pads = [_b((18, FOOT_W - 6, 0.6), (x, 0, 0.3)) for x in (-16, 16)]        # glue eraser slices here
    pads += [_b((8, 10, 6), (21, s2 * 8, 1)) for s2 in (-1, 1)]               # lightening, toe
    sole = D(sole, *pads)
    cx, cy = -4.0, -s * 5.5                                                     # servo body centre (sim: pos -0.004, -s*0.0055)
    cradle = _b((SG_H + 2 * WALL, SG_W + CLR + 2 * WALL, 8.0), (cx, cy, 1.6 + 4.0))   # overlaps the 2 mm sole
    pocket = _b((SG_H + CLR, SG_W + CLR, 12), (cx, cy, 3 + 6.1 + 1))
    shaft = _cyl(6.2, 8, (cx + SG_H / 2 + 1, cy + s * (SG_W / 2 - 5.9), ANKLE_Z), "x")
    tie = [_b((3, SG_W + 10, 1.6), (cx + dx, cy, 5)) for dx in (-6, 6)]          # zip-tie slots
    return D(U(sole, cradle), pocket, shaft, *tie)


def strut(length):
    """Flat link between two servo horns (replaces the ice-cream stick)."""
    m = _b((10, 2.6, length + 10), (0, 0, length / 2))
    return D(m, *strut_holes(length))


def knee_bracket(side):
    """Biped+: carries the knee SG90 with its shaft horizontal, pointing outward; the thigh strut screws to its top."""
    s = 1 if side == "L" else -1
    c = servo_collar(SG_EAR_Z - 2)
    c.apply_transform(trimesh.transformations.rotation_matrix(s * math.pi / 2, (1, 0, 0)))   # shaft -> +-y
    top = c.bounds[1][2]                              # sleeve top after the rotation
    tab = _b((10, 2.6, 14), (0, 0, top + 6))          # overlaps the sleeve by 1 mm so it prints as one piece
    tab = D(tab, _cyl(HORN_HOLE / 2, 10, (0, 0, top + 9), "y"), _cyl(0.7, 10, (0, 0, top + 4), "y"))
    return U(c, tab)


def head_mount():
    """Wedge that tilts the ESP32-CAM 25 degrees down; the kit pan-tilt plate is not needed with it."""
    base = _b((24, 30, 2), (0, 0, 1))
    face = _b((2, 30, 30), (0, 0, 15))
    face.apply_transform(trimesh.transformations.rotation_matrix(math.radians(CAM_TILT), (0, 1, 0), (0, 0, 3)))
    face.apply_translation((6, 0, 0))
    lens = _cyl(4.5, 20, (6 + 17 * math.sin(math.radians(CAM_TILT)), 0, 3 + 17 * math.cos(math.radians(CAM_TILT))), "x")
    win = _b((20, 18, 10), (6 + 8 * math.sin(math.radians(CAM_TILT)), 0, 3 + 8 * math.cos(math.radians(CAM_TILT))))
    gusset = _b((12, 2, 14), (0, 0, 7))
    gussets = []
    for y in (-14, 14):
        g = gusset.copy(); g.apply_translation((1, y, 0)); gussets.append(g)
    holes = [_cyl(1.1, 8, (sx * 8, sy * 10, 1)) for sx in (-1, 1) for sy in (-1, 1)]
    return D(U(base, face, *gussets), lens, win, *holes)


def tof_mount():
    """45-degree wedge for the VL53L0X (or VL53L5CX) under the front of the hip box."""
    plate = _b((3, 24, 20), (0, 0, 10))
    plate.apply_transform(trimesh.transformations.rotation_matrix(math.radians(TOF_TILT), (0, 1, 0), (0, 0, 0)))
    tab = _b((14, 24, 2.4), (-7, 0, 1.2))
    m = U(plate, tab)
    win = _b((12, 8, 6), (0, 0, 0))
    win.apply_transform(trimesh.transformations.rotation_matrix(math.radians(TOF_TILT), (0, 1, 0)))
    win.apply_translation((7, 0, 7))
    holes = [_cyl(1.1, 8, (-8, sy * 8, 1.2)) for sy in (-1, 1)]
    return D(m, win, *holes)


# ---------------------------------------------------------------- build
def parts(plus):
    hip_len = (HIP_Z + (KNEE_EXTRA if plus else 0)) - ANKLE_Z - 2 * 6     # horn centre to horn centre
    P = {"01_hip_box": hip_box(), "02_deck": deck(), "03_foot_L": foot("L"), "04_foot_R": foot("R"),
         "07_head_mount": head_mount(), "08_tof_mount": tof_mount()}
    if plus:
        half = hip_len / 2
        P.update({"05_thigh_L": strut(half - 6), "05_thigh_R": strut(half - 6), "06_shin_L": strut(half - 6),
                  "06_shin_R": strut(half - 6), "09_knee_bracket_L": knee_bracket("L"), "09_knee_bracket_R": knee_bracket("R")})
    else:
        P.update({"05_strut_L": strut(hip_len), "05_strut_R": strut(hip_len)})
    return P


def assembly(P, plus):
    """Places the printed parts roughly where they sit on the robot (servo bodies shown as blue blocks)."""
    hz = HIP_Z + (KNEE_EXTRA if plus else 0)
    items = []

    def put(name, T):
        m = P[name].copy(); m.apply_transform(T); items.append(m)
    tr = trimesh.transformations
    put("01_hip_box", tr.translation_matrix((0, 0, hz - FLOOR)))
    put("02_deck", tr.translation_matrix((0, 0, hz - FLOOR + BOX_H)))
    put("07_head_mount", tr.translation_matrix((BOX_L / 2 - 15, 0, hz - FLOOR + BOX_H + 2.4)))
    put("08_tof_mount", tr.translation_matrix((BOX_L / 2 + 2, 0, hz - FLOOR - 20)))
    for side, s in (("L", 1), ("R", -1)):
        put(f"0{3 if side == 'L' else 4}_foot_{side}", tr.translation_matrix((0, s * TRACK, 0)))
        if plus:
            k = (hz + ANKLE_Z) / 2
            put(f"05_thigh_{side}", tr.translation_matrix((SG_SHAFT_X, s * (TRACK + 8), k + 12)))
            put(f"06_shin_{side}", tr.translation_matrix((SG_SHAFT_X, s * (TRACK + 8), ANKLE_Z + 6)))
            put(f"09_knee_bracket_{side}", tr.translation_matrix((SG_SHAFT_X, s * (TRACK + 2), k)))
        else:
            put(f"05_strut_{side}", tr.translation_matrix((SG_SHAFT_X, s * (TRACK + 8), ANKLE_Z + 6)))
    return trimesh.util.concatenate(items)


def render(mesh, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(6, 6), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    tri = mesh.vertices[mesh.faces]
    n = mesh.face_normals
    shade = 0.45 + 0.55 * np.clip(n @ np.array([0.4, -0.5, 0.75]) / 1.0, 0, 1)
    col = np.c_[0.30 * shade, 0.55 * shade, 0.85 * shade, np.ones_like(shade)]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=col, linewidths=0))
    lo, hi = mesh.bounds
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.view_init(22, -55); ax.set_axis_off(); ax.set_title(title, fontsize=10)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    STL.mkdir(exist_ok=True); REN.mkdir(exist_ok=True)
    table = {}
    for plus, tag in ((False, "v3.1"), (True, "biped_plus")):
        P = parts(plus)
        sub = STL / tag
        sub.mkdir(exist_ok=True)
        rows = []
        for name, m in sorted(P.items()):
            assert m.is_watertight, f"{tag}/{name} is not watertight"
            assert len(m.split(only_watertight=False)) == 1, f"{tag}/{name} is not one connected piece"
            m.export(sub / f"{name}.stl")
            grams = m.volume / 1000 * 1.24 * 0.85            # PLA 1.24 g/cm3; thin parts print almost solid (~85 %)
            rows.append(dict(part=name, file=f"stl/{tag}/{name}.stl", size_mm=[round(float(x), 1) for x in m.extents],
                             grams=round(grams, 1)))
            if tag == "biped_plus" or not name.startswith(("05", "06", "09")):
                render(m, REN / f"{tag}_{name}.png", name)
        A = assembly(P, plus)
        A.export(sub / "00_assembly.stl")
        render(A, REN / f"{tag}_00_assembly.png", f"GazeMate {tag} - printed parts, assembled")
        table[tag] = dict(parts=rows, total_grams=round(sum(r["grams"] for r in rows), 1))
        print(tag, f"{len(rows)} parts, about {table[tag]['total_grams']} g of PLA")
    (HERE / "parts.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
