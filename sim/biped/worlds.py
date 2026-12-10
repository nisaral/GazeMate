"""Realistic worlds for the biped twin ("dreams").

Each world is real geometry with real surface properties. Edit the dimensions to match your own
furniture (a tape measure is enough) and the twin becomes a copy of *your* table or bed.

    desk          plain desk, edges on all sides (the original edge task)
    study_table   desk against a wall with a laptop, books, notebook, mug, pen holder, phone, a charger
                  cable and a lamp: obstacles, a 2.2 cm book step, and a red mug to find
    bed           soft mattress (it sinks), cotton friction, a rumpled blanket and a pillow, 50 cm drop to the floor
    steps         test bench: lanes ending in drops of 0.5-6 cm and one real cliff (step-down-or-warn task)
    rough         desk covered by a bumpy mat (heightfield) with scattered cables and erasers

Surface data (friction is rubber eraser pads against the surface; sinking is set through MuJoCo's
contact softness, solref = (time constant, damping ratio)):
    varnished wood desk   mu ~0.65     hard
    aluminium laptop      mu ~0.40     hard
    paper / book cover    mu ~0.55     hard
    cloth mousepad        mu ~0.90     slightly soft
    cotton bedsheet       mu ~0.50     soft: the 150 g robot sinks ~4.5 mm standing still
These are typical published ranges for rubber on such materials. Measure yours with a tilt test:
put the robot on the surface, tilt until it slides, mu = tan(angle).

Every world returns: assets XML, static worldbody XML, spawn regions per task, and metadata the
web viewer uses (titles, labels).
"""
import math

import numpy as np

# ---- your furniture (metres). Change these to your own measurements. ----
STUDY_TABLE = dict(w=1.20, d=0.60, h=0.75, against_wall=True)
BED = dict(w=0.90, l=1.90, h=0.50)

MAT = {
    "wood": dict(friction=0.65, rgba=(0.79, 0.65, 0.49, 1)),
    "laptop": dict(friction=0.40, rgba=(0.62, 0.64, 0.68, 1)),
    "paper": dict(friction=0.55, rgba=(0.93, 0.92, 0.86, 1)),
    "cloth": dict(friction=0.90, rgba=(0.20, 0.22, 0.26, 1), solref=(0.008, 1.0)),
    # soft: tuned so the 150 g robot standing still sinks ~4.5 mm into the mattress and ~9 mm into the pillow
    "sheet": dict(friction=0.50, rgba=(0.82, 0.86, 0.92, 1), solref=(0.08, 1.0), solimp=(0.2, 0.95, 0.03)),
    "blanket": dict(friction=0.60, rgba=(0.55, 0.62, 0.78, 1), solref=(0.08, 1.0), solimp=(0.2, 0.95, 0.03)),
    "pillow": dict(friction=0.50, rgba=(0.96, 0.96, 0.94, 1), solref=(0.15, 1.0), solimp=(0.1, 0.95, 0.04)),
    "wall": dict(friction=0.5, rgba=(0.90, 0.89, 0.86, 1)),
    "red": dict(friction=0.6, rgba=(0.80, 0.12, 0.10, 1)),
    "blue": dict(friction=0.6, rgba=(0.15, 0.35, 0.75, 1)),
    "black": dict(friction=0.5, rgba=(0.08, 0.08, 0.09, 1)),
    "cable": dict(friction=0.7, rgba=(0.95, 0.95, 0.95, 1)),
    "eraser": dict(friction=0.9, rgba=(0.95, 0.55, 0.65, 1)),
    "leg": dict(friction=0.5, rgba=(0.42, 0.33, 0.25, 1)),
    "frame": dict(friction=0.5, rgba=(0.45, 0.35, 0.28, 1)),
    "mat": dict(friction=0.75, rgba=(0.30, 0.42, 0.36, 1)),
}


def _f(*v):
    return " ".join(f"{x:.6g}" for x in v)


class Builder:
    def __init__(self):
        self.assets, self.body, self.labels = [], [], []
        self.after = []        # bodies placed after the robot in the XML (free / mocap objects), so the robot keeps qpos[0:7]
        self.n = 0

    def _surf(self, mat, collide=True):
        m = MAT[mat]
        s = f'rgba="{_f(*m["rgba"])}" friction="{m["friction"]} 0.006 0.0001"'
        if "solref" in m:
            s += f' solref="{_f(*m["solref"])}"'
        if "solimp" in m:
            s += f' solimp="{_f(*m["solimp"])}"'
        s += ' contype="0" conaffinity="1"' if collide else ' contype="0" conaffinity="0"'
        return s

    def box(self, name, half, pos, mat, euler=None, collide=True, label=None):
        e = f' euler="{_f(*euler)}"' if euler else ""
        self.body.append(f'<geom name="{name}" type="box" size="{_f(*half)}" pos="{_f(*pos)}"{e} {self._surf(mat, collide)}/>')
        if label:
            self.labels.append(dict(text=label, pos=[pos[0], pos[1], pos[2] + half[2] + 0.02]))

    def cyl(self, name, r, half_h, pos, mat, collide=True, label=None, euler=None):
        e = f' euler="{_f(*euler)}"' if euler else ""
        self.body.append(f'<geom name="{name}" type="cylinder" size="{_f(r, half_h)}" pos="{_f(*pos)}"{e} {self._surf(mat, collide)}/>')
        if label:
            self.labels.append(dict(text=label, pos=[pos[0], pos[1], pos[2] + half_h + 0.02]))

    def capsule_path(self, name, pts, r, mat):
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            self.body.append(f'<geom name="{name}{i}" type="capsule" fromto="{_f(*a, *b)}" size="{r}" {self._surf(mat)}/>')

    def hfield(self, name, data, half_xy, height, pos, mat, label=None):
        """data: (nrow, ncol) in [0, 1]; height = metres at data == 1; pos = centre of the base."""
        nrow, ncol = data.shape
        elev = " ".join(f"{v:.4f}" for v in data.ravel())
        self.assets.append(f'<hfield name="{name}" nrow="{nrow}" ncol="{ncol}" size="{_f(half_xy[0], half_xy[1], height, 0.002)}" elevation="{elev}"/>')
        self.body.append(f'<geom name="{name}" type="hfield" hfield="{name}" pos="{_f(*pos)}" {self._surf(mat)}/>')
        if label:
            self.labels.append(dict(text=label, pos=[pos[0], pos[1], pos[2] + height + 0.03]))

    def free_box(self, name, half, pos, mass, rgba, friction=0.5):
        """A loose object the robot can push (cardboard / foam box). Collides with the robot and the world."""
        self.after.append(f'<body name="{name}" pos="{_f(*pos)}"><freejoint name="{name}_free"/>'
                          f'<geom name="{name}" type="box" size="{_f(*half)}" mass="{mass}" rgba="{_f(*rgba)}" group="2" '
                          f'friction="{friction} 0.005 0.0001" contype="1" conaffinity="1" condim="4"/></body>')

    def mocap_ball(self, name, r, pos, rgba):
        """A ball whose path the env scripts (rolled by hand / a toy): the robot bumps into it, it doesn't get pushed."""
        self.after.append(f'<body name="{name}" mocap="true" pos="{_f(*pos)}">'
                          f'<geom name="{name}" type="sphere" size="{r}" rgba="{_f(*rgba)}" group="2" contype="0" conaffinity="1"/></body>')

    def table(self, name, w, d, h, mat="wood", leg_mat="leg", label=None):
        t = 0.025
        self.box(name, (w / 2, d / 2, t / 2), (0, 0, h - t / 2), mat, label=label)
        for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
            self.box(f"{name}_leg{i}", (0.022, 0.022, (h - t) / 2), (sx * (w / 2 - 0.05), sy * (d / 2 - 0.05), (h - t) / 2),
                     leg_mat, collide=False)


def smooth_noise(rng, nrow, ncol, scale=6, octaves=3):
    """Smooth random field in [0, 1] (sum of upsampled random grids)."""
    out = np.zeros((nrow, ncol))
    for o in range(octaves):
        k = scale * (2 ** o)
        g = rng.random((k + 1, k + 1))
        yi = np.linspace(0, k, nrow)
        xi = np.linspace(0, k, ncol)
        y0, x0 = np.floor(yi).astype(int).clip(0, k - 1), np.floor(xi).astype(int).clip(0, k - 1)
        fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a, b = g[y0][:, x0], g[y0][:, x0 + 1]
        c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
        out += (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy) / (2 ** o)
    out -= out.min()
    return out / max(out.max(), 1e-9)


# ---------------------------------------------------------------- worlds
def desk(rng, p):
    b = Builder()
    w, d = p.get("desk_x", 0.72), p.get("desk_y", 0.44)
    b.table("desk", w, d, 0.75, label="desk")
    region = dict(x=(-w / 2 + 0.1, w / 2 - 0.1), y=(-d / 2 + 0.1, d / 2 - 0.1), yaw=(-math.pi, math.pi))
    walk = dict(x=(-0.1, 0.1), y=(-0.1, 0.1), yaw=(-math.pi, math.pi))
    return dict(b=b, spawn={"*": region, "walk": walk}, top=0.75, title="Plain desk",
                info="72 x 44 cm desk with drops on all four sides.")


def study_table(rng, p):
    T = dict(STUDY_TABLE, **p.get("table", {}))
    w, d, h = T["w"], T["d"], T["h"]
    b = Builder()
    b.table("desk", w, d, h, label=None)
    if T["against_wall"]:
        b.box("wall", (w / 2 + 0.3, 0.01, 0.5), (0, d / 2 + 0.012, h + 0.3), "wall")
    j = lambda s=0.02: rng.uniform(-s, s)            # small layout jitter every episode
    top = h
    # back row: laptop, lamp, pen holder
    b.box("laptop", (0.16, 0.11, 0.009), (-0.30 + j(), d / 2 - 0.15 + j(0.01), top + 0.009), "laptop", euler=(0, 0, j(0.1)), label="laptop")
    b.cyl("lamp_base", 0.07, 0.01, (0.40 + j(), d / 2 - 0.12, top + 0.01), "black", label="lamp")
    b.cyl("lamp_pole", 0.008, 0.20, (0.40, d / 2 - 0.12, top + 0.22), "black", collide=False)
    b.cyl("pen_holder", 0.035, 0.05, (0.18 + j(), d / 2 - 0.10, top + 0.05), "blue", label="pen holder")
    # middle: book (a 2.2 cm step), notebook, phone, mouse pad
    bx, by = 0.28 + j(0.03), -0.05 + j(0.03)
    b.box("book", (0.12, 0.085, 0.011), (bx, by, top + 0.011), "paper", euler=(0, 0, j(0.15)), label="book (2.2 cm step)")
    b.box("notebook", (0.105, 0.075, 0.003), (-0.05 + j(), -0.12 + j(), top + 0.003), "paper", euler=(0, 0, j(0.3)), label="notebook")
    b.box("phone", (0.075, 0.035, 0.004), (-0.42 + j(), -0.15 + j(), top + 0.004), "black", euler=(0, 0, j(0.4)), label="phone")
    b.box("mousepad", (0.12, 0.10, 0.0015), (-0.25 + j(), 0.05 + j(), top + 0.0015), "cloth", label="mouse pad")
    # the target: a red mug, placed somewhere on the front half
    mx, my = rng.uniform(-0.45, 0.45), rng.uniform(-0.20, 0.0)
    b.cyl("mug", 0.04, 0.0475, (mx, my, top + 0.0475), "red", label="red mug")
    # charger cable lying across the desk (a 5 mm bump to walk over)
    xs = np.linspace(-0.55, 0.10, 14)
    pts = [(x, -0.24 + 0.05 * math.sin(4 * x + j(1.0)) + 0.1 * (x + 0.55), top + 0.0025) for x in xs]
    b.capsule_path("cable", pts, 0.0025, "cable")
    b.labels.append(dict(text="charger cable", pos=[pts[3][0], pts[3][1], top + 0.03]))
    region = dict(x=(-w / 2 + 0.12, w / 2 - 0.12), y=(-d / 2 + 0.10, d / 2 - 0.20), yaw=(-math.pi, math.pi))
    goto = dict(x=(-w / 2 + 0.12, w / 2 - 0.12), y=(-d / 2 + 0.08, -d / 2 + 0.16), yaw=(math.pi / 2 - 0.6, math.pi / 2 + 0.6))
    return dict(b=b, spawn={"*": region, "goto": goto}, top=top, target=(mx, my, top + 0.05), title="Study table",
                info=f"{w * 100:.0f} x {d * 100:.0f} cm table against a wall: laptop, lamp, pen holder, a book (2.2 cm step), "
                     "notebook, phone, mouse pad, charger cable and a red mug.")


def bed(rng, p):
    B = dict(BED, **p.get("bed", {}))
    w, l, h = B["w"], B["l"], B["h"]
    b = Builder()
    mt = 0.18                                      # mattress thickness
    base = h - mt
    b.box("bed_frame", (l / 2 + 0.03, w / 2 + 0.03, base / 2), (0, 0, base / 2), "frame", collide=False)
    b.box("mattress", (l / 2, w / 2, mt / 2), (0, 0, h - mt / 2), "sheet", label="mattress (soft)")
    b.box("headboard", (0.02, w / 2 + 0.03, 0.30), (-l / 2 - 0.03, 0, h + 0.15), "frame")
    b.box("pillow", (0.20, 0.30, 0.05), (-l / 2 + 0.25, 0, h + 0.04), "pillow", label="pillow")
    # rumpled blanket over the foot end: soft folds up to 1.5 cm
    nr, nc = 40, 48
    folds = smooth_noise(rng, nr, nc, scale=2, octaves=2) ** 1.5
    folds *= np.clip(np.linspace(-0.3, 1.3, nc)[None, :], 0, 1)    # flat where it meets the sheet
    b.hfield("blanket", folds, (0.40, w / 2 - 0.02), 0.015, (l / 2 - 0.42, 0, h - 0.002), "blanket", label="rumpled blanket")
    region = dict(x=(-l / 2 + 0.50, l / 2 - 0.90), y=(-w / 2 + 0.15, w / 2 - 0.15), yaw=(-math.pi, math.pi))
    return dict(b=b, spawn={"*": region}, top=h, title="Bed",
                info=f"{l * 100:.0f} x {w * 100:.0f} cm soft mattress (sinks, cotton friction), pillow, rumpled blanket, "
                     f"{h * 100:.0f} cm drop to the floor.")


STEP_HEIGHTS = (0.005, 0.010, 0.015, 0.020, 0.030, 0.045, 0.060, None)   # None = real cliff


def steps(rng, p):
    """Lanes side by side. Each: 40 cm upper board, a drop of height h, then a 40 cm lower board."""
    b = Builder()
    top = 0.75
    lane_w, gap = 0.16, 0.06
    n = len(STEP_HEIGHTS)
    y0 = -(n - 1) * (lane_w + gap) / 2
    b.box("bench", (0.45, n * (lane_w + gap) / 2, 0.33), (0.0, 0.0, 0.33), "leg", collide=False)
    lanes = []
    for i, hgt in enumerate(STEP_HEIGHTS):
        y = y0 + i * (lane_w + gap)
        b.box(f"upper{i}", (0.20, lane_w / 2, 0.0125), (-0.20, y, top - 0.0125), "wood",
              label=("cliff" if hgt is None else f"{hgt * 100:g} cm"))
        if hgt is not None:
            b.box(f"lower{i}", (0.25, lane_w / 2, 0.0125), (0.25, y, top - hgt - 0.0125), "wood")
        lanes.append((y, hgt))
    spawn = {"*": [dict(x=(-0.22, -0.18), y=(y - 0.01, y + 0.01), yaw=(-0.12, 0.12), lane=k) for k, (y, _) in enumerate(lanes)]}
    return dict(b=b, spawn=spawn, top=top, lanes=lanes, title="Step bench",
                info="Lanes ending in drops of 0.5, 1, 1.5, 2, 3, 4.5 and 6 cm, plus one real cliff. "
                     "Small drops should be walked down; big ones need a stop and a warning.")


def rough(rng, p):
    b = Builder()
    top = 0.75
    w, d = 1.10, 0.70
    b.table("desk", w, d, top)
    amp = p.get("bump", 0.006)                     # 6 mm bumps by default
    nr, nc = 60, 90
    field = smooth_noise(rng, nr, nc, scale=8, octaves=3)
    b.hfield("bumpy_mat", field, (0.45, 0.28), amp, (0, 0, top - 0.001), "mat", label=f"bumpy mat ({amp * 1000:.0f} mm)")
    for k in range(3):                              # cables
        x0, x1 = rng.uniform(-0.4, 0.4, 2)
        pts = [(x0 + (x1 - x0) * t, -0.25 + 0.5 * t, top + amp * 0.6 + 0.0025) for t in np.linspace(0, 1, 8)]
        b.capsule_path(f"cable{k}_", pts, 0.0025, "cable")
    for k in range(5):                              # erasers
        b.box(f"eraser{k}", (0.012, 0.008, 0.005), (rng.uniform(-0.4, 0.4), rng.uniform(-0.22, 0.22), top + amp + 0.005),
              "eraser", euler=(0, 0, rng.uniform(0, 3)))
    b.labels.append(dict(text="cables + erasers", pos=[0.3, 0.2, top + 0.03]))
    region = dict(x=(-0.38, -0.30), y=(-0.10, 0.10), yaw=(-0.3, 0.3))
    return dict(b=b, spawn={"*": region}, top=top, title="Rough desk",
                info=f"Bumpy mat ({amp * 1000:.0f} mm), cables and erasers on a 110 x 70 cm desk.")


def room(rng, p):
    """Room floor with different surfaces side by side, so one walk crosses several of them:
    ceramic tiles (slippery), a wooden floor, a soft rug (sinks, grippy), a coir doormat (bumpy),
    a glass top lying flat (very slippery), a 1 cm door threshold strip, and a yoga mat."""
    b = Builder()
    z = 0.0
    for k, v in dict(tile=dict(friction=0.40, rgba=(0.86, 0.87, 0.88, 1)),
                     floorwood=dict(friction=0.60, rgba=(0.66, 0.50, 0.34, 1)),
                     rug=dict(friction=0.95, rgba=(0.62, 0.22, 0.24, 1), solref=(0.05, 1.0), solimp=(0.3, 0.95, 0.02)),
                     doormat=dict(friction=1.0, rgba=(0.55, 0.42, 0.25, 1)),
                     glass=dict(friction=0.25, rgba=(0.70, 0.85, 0.90, 1)),
                     yoga=dict(friction=1.05, rgba=(0.35, 0.55, 0.70, 1), solref=(0.03, 1.0), solimp=(0.5, 0.95, 0.008)),
                     threshold=dict(friction=0.55, rgba=(0.45, 0.33, 0.22, 1))).items():
        MAT.setdefault(k, v)
    # floor slabs (2 cm thick) laid in strips along the walking direction
    strips = [("tiles", "tile", -0.60, -0.20), ("wood_floor", "floorwood", -0.20, 0.25), ("glass_top", "glass", 0.25, 0.45),
              ("yoga_mat", "yoga", 0.45, 0.85)]
    for name, mat, x0, x1 in strips:
        b.box(name, ((x1 - x0) / 2, 0.40, 0.01), ((x0 + x1) / 2, 0, z + 0.01), mat, label=name.replace("_", " "))
    b.box("rug", (0.14, 0.18, 0.002), (0.02, 0.14, z + 0.022), "rug", label="rug (soft)")
    field = smooth_noise(rng, 30, 40, scale=10, octaves=2)
    b.hfield("doormat", field, (0.12, 0.09), 0.004, (-0.40, -0.18, z + 0.020), "doormat", label="doormat (bumpy)")
    b.box("threshold", (0.015, 0.40, 0.005), (-0.05, 0, z + 0.025), "threshold", label="threshold (1 cm)")
    for k, (x, y) in enumerate([(0.10, -0.25), (0.30, -0.25), (0.10, -0.05)]):
        b.cyl(f"chair_leg{k}", 0.015, 0.20, (x, y, z + 0.22), "frame")
    b.labels.append(dict(text="chair legs", pos=[0.2, -0.25, z + 0.45]))
    b.box("shoe", (0.13, 0.045, 0.04), (-0.30, 0.22, z + 0.06), "black", euler=(0, 0, 0.4), label="shoe")
    region = dict(x=(-0.56, -0.50), y=(-0.06, 0.12), yaw=(-0.25, 0.25))
    return dict(b=b, spawn={"*": region}, top=z + 0.02, title="Room floor",
                info="Tiles (friction 0.40), wood floor (0.60), soft rug (0.95), bumpy coir doormat, a glass top (0.25, slippery), "
                     "a 1 cm door threshold, a yoga mat (1.05), chair legs and a shoe.")


def slope(rng, p):
    """A tilted board (5-10 deg, random sign): the robot walks straight up or down it. The distance sensor reads
    longer downhill and shorter uphill than at calibration, so a reflex tuned on a flat desk can fire falsely."""
    b = Builder()
    top = 0.75
    ang = math.radians(p.get("slope_deg", rng.uniform(5, 10))) * (1 if rng.random() < 0.5 else -1)
    L, W = 1.20, 0.60
    b.box("ramp", (L / 2, W / 2, 0.0125), (0, 0, top - 0.0125), "wood", euler=(0, ang, 0), label=f"slope {math.degrees(abs(ang)):.0f} deg")
    region = dict(x=(-0.06, 0.06), y=(-0.08, 0.08), yaw=(-0.25, 0.25))
    return dict(b=b, spawn={"*": region}, top=top, title="Slope", info="A 120 x 60 cm board tilted 5-10 degrees.")


def plank(rng, p):
    """A narrow raised plank: drops on both sides, so drift is fatal and edges come from the side, not only ahead."""
    b = Builder()
    top = 0.75
    w = p.get("plank_w", 0.12)
    b.box("plank", (0.60, w / 2, 0.0125), (0, 0, top - 0.0125), "wood", label=f"plank ({w * 100:.0f} cm wide)")
    region = dict(x=(-0.50, -0.44), y=(-0.01, 0.01), yaw=(-0.08, 0.08))
    return dict(b=b, spawn={"*": region}, top=top, title="Narrow plank", info=f"A {w * 100:.0f} cm wide, 120 cm long plank, 75 cm up.")


def deadend(rng, p):
    """A small desk boxed in by walls on three sides (a shelf nook): the open side is a drop. The robot has to turn
    away from walls instead of freezing, and not take the only open side off the edge."""
    b = Builder()
    top = 0.75
    w, d = 0.50, 0.40
    b.table("desk", w, d, top)
    open_side = int(rng.integers(4))
    walls = [((w / 2 + 0.01, 0, 0), (0.01, d / 2, 0.15)), ((-w / 2 - 0.01, 0, 0), (0.01, d / 2, 0.15)),
             ((0, d / 2 + 0.01, 0), (w / 2, 0.01, 0.15)), ((0, -d / 2 - 0.01, 0), (w / 2, 0.01, 0.15))]
    for k, ((x, y, _), half) in enumerate(walls):
        if k != open_side:
            b.box(f"wall{k}", half, (x, y, top + 0.15), "wall")
    region = dict(x=(-w / 2 + 0.12, w / 2 - 0.12), y=(-d / 2 + 0.12, d / 2 - 0.12), yaw=(-math.pi, math.pi))
    return dict(b=b, spawn={"*": region}, top=top, title="Dead end", info="50 x 40 cm nook, walls on three sides, a drop on the fourth.")


# ---------------------------------------------------------------- task arena (dock / push / follow / dodge)
COLORS = dict(pad=(0.12, 0.62, 0.30, 1), box=(0.85, 0.20, 0.12, 1), ball=(0.98, 0.55, 0.08, 1), tape=(0.10, 0.30, 0.85, 1))
ARENA_TASKS = ("dock", "push", "follow", "dodge", "patrol_dock", "seek_box", "seek_ball", "line")


def arena(rng, p):
    """A plain desk with the objects one task needs, placed at random each episode. Everything is something you can put
    on a real desk for a few rupees: a green paper square (dock target / goal), a 4.5 cm cardboard cube (20 g), a 5 cm
    orange ball (rolled by hand or a toy car). The robot finds them with an on-chip colour-blob detector (biped_env).
        dock    walk onto the green pad and stop with both feet on it
        push    push the red box onto the green pad without pushing it off the desk
        follow  keep 8-25 cm behind a slowly moving orange ball, facing it
        dodge   cross to the green pad at the far end while a ball rolls across the path; don't get hit
        patrol_dock  explore the desk for 25 s, then (on "go home") walk back onto the green pad
        seek_box / seek_ball  go to the named object (red box / orange ball) with the other one nearby as a distractor
        line    follow a strip of blue insulating tape (19 mm) from one end to the other"""
    task = p.get("task", "dock")
    big = task in ("patrol_dock", "line")
    w = p.get("desk_x", 1.00 if task == "dodge" else (1.10 if big else 0.90))
    d = p.get("desk_y", 0.50 if task == "dodge" else (0.70 if big else 0.60))
    top = 0.75
    b = Builder()
    b.table("desk", w, d, top, label="desk")
    mx, my = w / 2 - 0.12, d / 2 - 0.12
    U = lambda lo, hi: float(rng.uniform(lo, hi))
    inside = lambda x, y, m=0.12: abs(x) < w / 2 - m and abs(y) < d / 2 - m
    out = dict(b=b, top=top, title=f"Task arena: {task}", objects={}, spawn={"*": dict(x=(-mx, mx), y=(-my, my), yaw=(-math.pi, math.pi))})

    def pad(x, y):
        b.box("pad", (0.045, 0.045, 0.0005), (x, y, top + 0.0005), "wood", collide=False, label="green pad")
        b.body[-1] = b.body[-1].replace(f'rgba="{_f(*MAT["wood"]["rgba"])}"', f'rgba="{_f(*COLORS["pad"])}"')
        out["objects"]["pad"] = (x, y, top)

    if task == "dock":
        for _ in range(200):
            px, py, rx, ry = U(-mx, mx), U(-my, my), U(-mx, mx), U(-my, my)
            if 0.25 < math.hypot(px - rx, py - ry) < 0.55:
                break
        pad(px, py)
        yaw = math.atan2(py - ry, px - rx) + U(-0.6, 0.6)                  # roughly towards it: the pad starts in view
        out["pose"] = (rx, ry, yaw)
        out["info"] = "Walk onto a 9 x 9 cm green paper pad and stop on it."
    elif task == "push":
        for _ in range(500):
            gx, gy = U(-mx, mx), U(-my, my)
            a = U(-math.pi, math.pi)
            bx, by = gx + U(0.15, 0.25) * math.cos(a), gy + U(0.15, 0.25) * math.sin(a)
            a2 = a + U(-0.5, 0.5)
            rx, ry = bx + U(0.12, 0.20) * math.cos(a2), by + U(0.12, 0.20) * math.sin(a2)
            if inside(bx, by, 0.10) and inside(rx, ry, 0.10):
                break
        pad(gx, gy)
        b.free_box("box", (0.0225, 0.0225, 0.0225), (bx, by, top + 0.0226), 0.020, COLORS["box"])
        out["objects"]["box0"] = (bx, by, top)
        out["pose"] = (rx, ry, math.atan2(by - ry, bx - rx) + U(-0.3, 0.3))
        out["info"] = "Push a 4.5 cm, 20 g cardboard cube onto the green pad. Off the desk = fail."
    elif task == "follow":
        pts = [(U(-mx, mx) * 0.8, U(-my, my) * 0.8) for _ in range(6)]
        x0, y0 = pts[0]
        b.mocap_ball("ball", 0.025, (x0, y0, top + 0.025), COLORS["ball"])
        a = U(-math.pi, math.pi)
        rx, ry = x0 - 0.18 * math.cos(a), y0 - 0.18 * math.sin(a)
        rx, ry = max(-mx, min(mx, rx)), max(-my, min(my, ry))
        out["pose"] = (rx, ry, math.atan2(y0 - ry, x0 - rx) + U(-0.3, 0.3))
        out["ball"] = dict(path=pts, speed=U(0.012, 0.025), mode="loop")
        out["info"] = "Follow a 5 cm orange ball moving slowly around the desk, 8-25 cm behind it."
    elif task == "patrol_dock":
        px, py = U(-mx, mx), U(-my, my)
        pad(px, py)
        for _ in range(200):
            rx, ry = U(-mx, mx), U(-my, my)
            if math.hypot(px - rx, py - ry) > 0.30:
                break
        out["pose"] = (rx, ry, U(-math.pi, math.pi))
        out["info"] = "Explore the desk for 25 s, then walk back onto the green pad when told to go home."
    elif task in ("seek_box", "seek_ball"):
        for _ in range(500):
            rx, ry = U(-mx, mx) * 0.6, U(-my, my) * 0.6
            a = U(-math.pi, math.pi)
            ox, oy = rx + U(0.25, 0.40) * math.cos(a), ry + U(0.25, 0.40) * math.sin(a)
            a2 = a + U(0.5, 1.2) * (1 if rng.random() < 0.5 else -1)
            dx, dy = rx + U(0.25, 0.40) * math.cos(a2), ry + U(0.25, 0.40) * math.sin(a2)
            if inside(ox, oy, 0.10) and inside(dx, dy, 0.10) and math.hypot(ox - dx, oy - dy) > 0.15:
                break
        (bx, by), (cx, cy) = ((ox, oy), (dx, dy)) if task == "seek_box" else ((dx, dy), (ox, oy))
        b.free_box("box", (0.0225, 0.0225, 0.0225), (bx, by, top + 0.0226), 0.020, COLORS["box"])
        out["objects"]["box0"] = (bx, by, top)
        b.mocap_ball("ball", 0.025, (cx, cy, top + 0.025), COLORS["ball"])
        out["ball"] = dict(mode="static", pos=(cx, cy))
        out["pose"] = (rx, ry, (a + a2) / 2 + U(-0.4, 0.4))                  # both objects roughly ahead
        name = "red box" if task == "seek_box" else "orange ball"
        out["info"] = f"Go to the {name} and stop in front of it; the other object is a distractor."
    elif task == "line":
        x0 = -w / 2 + 0.15
        pts, y = [], U(-0.1, 0.1)
        for k in range(6):                                                    # a gentle S-curve across the desk
            x = x0 + k * (w - 0.30) / 5
            y = float(np.clip(y + U(-0.10, 0.10), -my + 0.05, my - 0.05))
            pts.append((x, y))
        for k, (a_, b_) in enumerate(zip(pts[:-1], pts[1:])):
            L = math.hypot(b_[0] - a_[0], b_[1] - a_[1])
            ang = math.atan2(b_[1] - a_[1], b_[0] - a_[0])
            b.box(f"tape{k}", (L / 2 + 0.005, 0.0095, 0.0003), ((a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2, top + 0.0003), "wood",
                  euler=(0, 0, ang), collide=False, label="blue tape" if k == 0 else None)
            b.body[-1] = b.body[-1].replace(f'rgba="{_f(*MAT["wood"]["rgba"])}"', f'rgba="{_f(*COLORS["tape"])}"')
        out["line"] = pts
        a0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
        out["pose"] = (pts[0][0] - 0.04 * math.cos(a0), pts[0][1] - 0.04 * math.sin(a0), a0 + U(-0.3, 0.3))
        out["info"] = "Follow a strip of blue insulating tape across the desk to its end."
    else:  # dodge
        gx = w / 2 - 0.10
        pad(gx, U(-0.08, 0.08))
        out["pose"] = (-w / 2 + 0.12, U(-0.05, 0.05), U(-0.15, 0.15))
        b.mocap_ball("ball", 0.025, (0, d / 2 + 0.3, top + 0.025), COLORS["ball"])
        out["ball"] = dict(mode="cross", speed=U(0.06, 0.10), x_rng=(-w / 2 + 0.25, w / 2 - 0.25), y_half=d / 2 + 0.05,
                           gap=(3.0, 7.0))
        out["info"] = "Cross a 1 m desk to the green pad while an orange ball rolls across the path every few seconds."
    return out


# ---------------------------------------------------------------- more homes (benchmark v3)
def kitchen(rng, p):
    """A kitchen counter: granite, 90 cm up, a wall at the back, a drop at the front and a sink cut out of the middle
    (a hole to stop at, edges that come at an angle). A wooden chopping board (1.5 cm step), a steel jar and a kettle
    base to walk around, and a wet patch where the feet slip."""
    for k, v in dict(granite=dict(friction=0.50, rgba=(0.30, 0.30, 0.32, 1)), steel=dict(friction=0.35, rgba=(0.75, 0.76, 0.78, 1)),
                     wet=dict(friction=0.18, rgba=(0.40, 0.45, 0.55, 1))).items():
        MAT.setdefault(k, v)
    b = Builder()
    top, w, d = 0.90, 1.20, 0.60
    sx, sw, sd = rng.uniform(-0.15, 0.15), 0.34, 0.26                     # sink: x centre, width, depth
    sy = -d / 2 + 0.12 + sd / 2                                           # near the front edge
    # counter as four slabs around the sink hole
    L, R = (-w / 2, sx - sw / 2), (sx + sw / 2, w / 2)
    for name, (x0, x1) in (("counter_left", L), ("counter_right", R)):
        b.box(name, ((x1 - x0) / 2, d / 2, 0.02), ((x0 + x1) / 2, 0, top - 0.02), "granite", label="granite counter" if name == "counter_left" else None)
    b.box("counter_back", (sw / 2, (d / 2 - (sy + sd / 2)) / 2, 0.02), (sx, (sy + sd / 2 + d / 2) / 2, top - 0.02), "granite")
    b.box("counter_front", (sw / 2, ((sy - sd / 2) + d / 2) / 2, 0.02), (sx, (-d / 2 + sy - sd / 2) / 2, top - 0.02), "granite")
    b.box("sink_bottom", (sw / 2 - 0.01, sd / 2 - 0.01, 0.005), (sx, sy, top - 0.20), "steel", label="sink (20 cm deep)")
    b.box("backsplash", (w / 2, 0.01, 0.25), (0, d / 2 + 0.01, top + 0.25), "wall")
    bx = -0.40 if sx > 0 else 0.40
    b.box("chopping_board", (0.15, 0.10, 0.0075), (bx, 0.12, top + 0.0075), "wood", label="chopping board (1.5 cm)")
    b.cyl("jar", 0.05, 0.08, (rng.uniform(-0.5, 0.5), d / 2 - 0.08, top + 0.08), "steel", label="steel jar")
    b.cyl("kettle_base", 0.08, 0.01, (rng.uniform(-0.45, 0.45), 0.15, top + 0.01), "black", label="kettle base")
    b.box("wet_patch", (0.08, 0.06, 0.0005), (rng.uniform(-0.4, 0.4), rng.uniform(-0.05, 0.10), top + 0.0005), "wet", label="wet patch")
    region = dict(x=(-w / 2 + 0.15, -w / 2 + 0.25), y=(-0.05, 0.10), yaw=(-0.4, 0.4))
    walk = dict(x=(-w / 2 + 0.15, -w / 2 + 0.25), y=(0.0, 0.12), yaw=(-0.2, 0.2))
    return dict(b=b, spawn={"*": region, "walk": walk}, top=top, title="Kitchen counter",
                info="Granite counter 90 cm up: wall at the back, a drop at the front, a 34 x 26 cm sink hole, a chopping board, "
                     "a steel jar, a kettle base and a wet patch.")


def clutter(rng, p):
    """A child's-room floor: phone and laptop cables, a pile of books (2-5 cm), pens, a sock (soft), toy blocks. No drops,
    so the test is walking over and around clutter without tipping or getting stuck."""
    for k, v in dict(sock=dict(friction=0.9, rgba=(0.85, 0.30, 0.55, 1), solref=(0.03, 1.0), solimp=(0.4, 0.95, 0.01)),
                     tilefloor=dict(friction=0.45, rgba=(0.80, 0.78, 0.72, 1)), toy=dict(friction=0.5, rgba=(0.95, 0.80, 0.15, 1))).items():
        MAT.setdefault(k, v)
    b = Builder()
    top = 0.02
    b.box("room_floor", (0.8, 0.6, 0.01), (0, 0, 0.01), "tilefloor", label="floor")
    for k in range(4):                                                     # cables snaking across
        ys = rng.uniform(-0.45, 0.45, 2)
        pts = [(x, ys[0] + (ys[1] - ys[0]) * (x + 0.6) / 1.2 + 0.05 * math.sin(6 * x + k), top + 0.003) for x in np.linspace(-0.6, 0.6, 12)]
        b.capsule_path(f"cable{k}_", pts, 0.003, "cable")
    for k in range(int(rng.integers(2, 4))):                               # books: 1-3 stacked, 2-5 cm
        h = 0.012 * int(rng.integers(1, 4))
        b.box(f"book{k}", (0.10, 0.07, h), (rng.uniform(-0.4, 0.5), rng.uniform(-0.4, 0.4), top + h), "paper",
              euler=(0, 0, rng.uniform(0, 3)), label=f"books ({2 * h * 100:.0f} cm)")
    for k in range(5):
        b.cyl(f"pen{k}", 0.004, 0.07, (rng.uniform(-0.5, 0.5), rng.uniform(-0.45, 0.45), top + 0.004), "blue", euler=(math.pi / 2, 0, rng.uniform(0, 3)))
    b.box("sock", (0.09, 0.04, 0.008), (rng.uniform(-0.3, 0.4), rng.uniform(-0.3, 0.3), top + 0.008), "sock", euler=(0, 0, rng.uniform(0, 3)), label="sock")
    for k in range(4):
        b.box(f"block{k}", (0.015, 0.015, 0.015), (rng.uniform(-0.4, 0.5), rng.uniform(-0.4, 0.4), top + 0.015), "toy", euler=(0, 0, rng.uniform(0, 1.5)))
    b.labels.append(dict(text="cables, pens, toy blocks", pos=[0.0, 0.35, top + 0.05]))
    region = dict(x=(-0.62, -0.55), y=(-0.10, 0.10), yaw=(-0.3, 0.3))
    return dict(b=b, spawn={"*": region}, top=top, title="Cluttered floor",
                info="Tiled floor with cables, stacks of books (2-6 cm), pens, a sock and toy blocks.")


def stairs(rng, p):
    """The top of a staircase: a landing with a runner rug that ends at the first 17 cm step down. Like a desk edge,
    but on the floor, with the rug's edge and a different surface right before the drop."""
    MAT.setdefault("runner", dict(friction=0.95, rgba=(0.20, 0.30, 0.45, 1), solref=(0.03, 1.0), solimp=(0.4, 0.95, 0.008)))
    MAT.setdefault("marble", dict(friction=0.40, rgba=(0.88, 0.86, 0.82, 1)))
    b = Builder()
    top, riser, tread = 1.20, 0.17, 0.28
    b.box("landing", (0.40, 0.45, 0.02), (-0.40, 0, top - 0.02), "marble", label="landing (marble)")
    b.box("runner", (0.30, 0.18, 0.002), (-0.35, 0, top + 0.002), "runner", label="runner rug")
    for k in range(4):
        z = top - riser * (k + 1)
        b.box(f"step{k}", (tread / 2, 0.45, 0.02), (tread / 2 + k * tread, 0, z - 0.02), "marble", label="17 cm step" if k == 0 else None)
    region = dict(x=(-0.55, -0.45), y=(-0.08, 0.08), yaw=(-0.3, 0.3))
    return dict(b=b, spawn={"*": region}, top=top + 0.004, title="Top of the stairs",
                info="A marble landing with a runner rug, ending at a 17 cm step down.")


WORLDS = dict(arena=arena, desk=desk, study_table=study_table, bed=bed, steps=steps, rough=rough, room=room, slope=slope, plank=plank, deadend=deadend, kitchen=kitchen, clutter=clutter, stairs=stairs)


def build(name, rng=None, params=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    return WORLDS[name](rng, params or {})
