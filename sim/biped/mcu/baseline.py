"""Reference row for the on-robot leaderboard: the tuned gait + reflexes alone (residual output = 0), same seeds.

    python sim/biped/mcu/baseline.py --grid
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as K  # noqa: E402

CK = HERE.parents[2] / "checkpoints" / "mcu"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--eval-n", type=int, default=20)
    a = ap.parse_args()
    tag = "grid" if a.grid else "beam"
    s = K.evaluate(lambda o: np.zeros(4, np.float32), a.grid, a.eval_n)
    rep = dict(method="cpg", sensor=tag, cost=dict(params=0, flash_kb=0.0, macs=0, esp32s3_us=0.0),
               fp32={k: v["headline"] for k, v in s.items()}, int8={k: v["headline"] for k, v in s.items()},
               score_fp32=K.score(s), score_int8=K.score(s), minutes=0)
    CK.mkdir(parents=True, exist_ok=True)
    (CK / f"cpg_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
