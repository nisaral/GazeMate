"""Re-export a trained brain to int8 with the last layer refitted (export.refit_output). No retraining.

The saved float actor drives a few episodes of each of its tasks to collect calibration inputs, then the int8 header and
.gmb file are rewritten and scored on the standard benchmark seeds. Use it when a brain's int8 score is well below its
float score. It does not always help: on 40 fresh seeds per task (320 runs) it took taskbc8wb_beam from 278 to 285
successes (docking 31 to 40 of 40) but taskbc8w_beam, which had lost nothing to rounding, went from 295 to 290.

    python tools/requantize.py taskbc8wb_beam          # CPU, a few minutes; then run tools/make_brains.py
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK, FW = ROOT / "checkpoints" / "mcu", ROOT / "firmware" / "policies"
CALIB_SEED = 30000                                         # training uses 10000-29999, the benchmark 5000+


def _load(stem):
    import numpy as np
    d = np.load(CK / f"{stem}.npz", allow_pickle=True)
    return dict(layers=list(d["layers"]), mean=d["mean"], std=d["std"])


def _drive(job):
    stem, sid, grid, cam_edge, seed = job
    import common as K
    import export as X
    actor, obs = _load(stem), []

    def policy(o):
        obs.append(o.copy())
        return X.fp32_forward(actor, o)
    K.run(K.make_env(sid, grid, cam_edge=cam_edge), policy, seed)
    return obs


def _score(job):
    stem, sid, grid, cam_edge, n = job
    import common as K
    import export as X
    return K.evaluate(X.Int8Actor(X.read_brain(FW / f"brain_{stem}.gmb")), grid, n, sids=[sid], cam_edge=cam_edge)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="<name>_<sensor>, e.g. taskbc8wb_beam")
    ap.add_argument("--episodes", type=int, default=20, help="calibration episodes per task")
    ap.add_argument("--eval-n", type=int, default=20)
    ap.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    rep = json.loads((CK / f"{a.stem}.json").read_text())
    os.environ.update(GAZEMATE_LENS=rep.get("lens", "normal"), GAZEMATE_BALL=str(int(bool(rep.get("ball")))),
                      GAZEMATE_ROBOT=rep.get("robot", "biped"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      PYTHONPATH=str(ROOT / "sim" / "biped" / "mcu"))   # the worker processes read these
    sys.path.insert(0, str(ROOT / "sim" / "biped" / "mcu"))
    import numpy as np
    import common as K
    import export as X
    grid, cam_edge, sids = rep["sensor"] == "grid", bool(rep.get("cam_edge")), rep["sids"]
    old = X.read_brain(FW / f"brain_{a.stem}.gmb")          # keep its input flags
    actor = _load(a.stem)
    with mp.Pool(a.procs) as pool:
        runs = pool.map(_drive, [(a.stem, s, grid, cam_edge, CALIB_SEED + k) for s in sids for k in range(a.episodes)], chunksize=1)
        obs = np.array([o for r in runs for o in r], np.float32)
        q = X.refit_output(X.quantize(actor, obs), actor, obs)
        h = X.write_header(q, FW / f"policy_{a.stem}.h", "policy", note=f"DAgger student, {rep['sensor']} sensor, obs_mode=mcu, residual actions")
        X.write_brain(q, FW / f"brain_{a.stem}.gmb", name=a.stem, **{k: old[k] for k in ("grid", "arena", "arena8", "cam_edge", "wide", "ball")})
        i8 = {}
        for r in pool.map(_score, [(a.stem, s, grid, cam_edge, a.eval_n) for s in sids], chunksize=1):
            i8.update(r)
    rep.setdefault("score_int8_plain", rep["score_int8"])   # the score with plain rounding, kept for the record
    rep.update(int8={k: v["headline"] for k, v in i8.items()}, score_int8=K.score(i8), int8_export="refit")
    try:
        rep["c_parity"] = X.c_parity(q, h, obs[:300])
    except FileNotFoundError:
        print("no gcc here: C parity check skipped")
    (CK / f"{a.stem}.json").write_text(json.dumps(rep, indent=1))
    print(len(obs), "calibration states;", json.dumps(rep["int8"]), "score", rep["score_int8"], "was", rep["score_int8_plain"])


if __name__ == "__main__":
    main()
