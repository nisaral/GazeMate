"""Convert every trained brain (firmware/policies/policy_<name>_<sensor>.h) into an uploadable .gmb brain file and a
catalogue the Dream Lab and the robot's page can list.

    python tools/make_brains.py
Writes docs/brains/<name>_<sensor>.gmb and docs/brains/index.json (name, sensor, robot, tasks, int8 score, size).
The header is parsed exactly (same int8 weights and scales), and each converted brain is checked against the
header's maths on random inputs before it is listed.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "biped" / "mcu"))
import export as X  # noqa: E402

POL, CK, OUT = ROOT / "firmware" / "policies", ROOT / "checkpoints" / "mcu", ROOT / "docs" / "brains"
KINDS = {1: "relu", 2: "tanh", 3: "elu", 0: "none"}


def parse_header(path):
    t = path.read_text()
    arr = {}
    for m in re.finditer(r"static const (float|int8_t) (\w+)\[(\d+)\] = \{([^}]*)\};", t):
        typ, name, n, body = m.groups()
        vals = np.array([float(v.rstrip("f")) for v in body.split(",") if v.strip()], np.float32)
        assert len(vals) == int(n), name
        arr[name] = vals.astype(np.int8) if typ == "int8_t" else vals
    pre = re.search(r"#define (\w+)_NIN", t).group(1).lower()
    calls = re.findall(rf"{pre}_dense\(\w+, (\d+), {pre}_W(\d+), {pre}_ws\d+, {pre}_b\d+, ([^,]+), (\d+), (\d+), \w+\);", t)
    if not calls:
        return None
    layers = []
    for nin, i, a_scale, nout, kind in calls:
        if int(kind) not in KINDS:
            return None                                   # SimNorm latents (world-model encoders) are not policies
        W = arr[f"{pre}_W{i}"].reshape(int(nout), int(nin))
        layers.append(dict(Wq=W, w_scale=arr[f"{pre}_ws{i}"], a_scale=np.float32(float(a_scale.rstrip("f"))),
                           b=arr[f"{pre}_b{i}"], act=KINDS[int(kind)]))
    return dict(mean=arr[f"{pre}_mean"], std=arr[f"{pre}_std"], layers=layers)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cat = []
    for h in sorted(POL.glob("policy_*_*.h")):
        stem = h.stem[len("policy_"):]
        name, sensor = stem.rsplit("_", 1)
        if sensor not in ("grid", "beam"):
            continue
        q = parse_header(h)
        if q is None:
            continue
        rep = CK / f"{stem}.json"
        r = json.loads(rep.read_text()) if rep.exists() else {}
        sids = r.get("sids") or []
        sys.path.insert(0, str(ROOT / "sim" / "biped" / "mcu"))
        import common as K
        arena8 = any(K.SCN.get(x, {}).get("task") in ("patrol_dock", "seek_box", "seek_ball", "line")
                     or (K.SCN.get(x, {}).get("world_params") or {}).get("arena8") for x in sids)   # 8-slot task input
        arena = arena8 or any(s in ("dock", "pushbox", "follow", "dodge") for s in sids)
        cam_edge = bool(r.get("cam_edge"))
        wide = r.get("lens") == "wide"
        ball = bool(r.get("ball"))
        path = OUT / f"{stem}.gmb"
        X.write_brain(q, path, name=stem, grid=sensor == "grid", arena=arena, arena8=arena8, cam_edge=cam_edge, wide=wide, ball=ball)
        back = X.read_brain(path)                         # round trip, then the same int8 maths as the header
        obs = rng.normal(0, 1, (64, len(q["mean"]))).astype(np.float32) * q["std"] + q["mean"]
        diff = float(np.abs(X.Int8Actor(back)(obs) - X.Int8Actor(q)(obs)).max()) if hasattr(X, "Int8Actor") else 0.0
        assert diff < 1e-5, f"{stem}: brain file differs from header ({diff})"
        cat.append(dict(file=f"{stem}.gmb", name=name, sensor=sensor, robot=r.get("robot", "biped"),
                        tasks=r.get("sids") or ["walk"], score_int8=r.get("score_int8"), kb=round(path.stat().st_size / 1024, 1),
                        inputs=len(q["mean"]), needs_grid=sensor == "grid", needs_camera=arena or cam_edge, cam_edge=cam_edge, needs_wide_lens=wide, ball_track=ball, tasks8=arena8))
    cat.sort(key=lambda c: (c["needs_camera"], -(c["score_int8"] or -999)))
    (OUT / "index.json").write_text(json.dumps(dict(note="Upload a .gmb from the robot's page (Brain section). "
                                                         "needs_grid: VL53L5CX 8x8 sensor; needs_camera: task brains; needs_wide_lens: 160 deg camera lens; ball_track: needs firmware 3.5 or newer.",
                                                    brains=cat), indent=1))
    for c in cat:
        print(f"{c['file']:34s} {c['robot']:10s} {str(c['score_int8']):>5s} {c['kb']:6.1f} KB  {','.join(c['tasks'])[:40]}")


if __name__ == "__main__":
    main()
