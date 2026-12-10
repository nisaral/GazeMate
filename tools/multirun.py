"""Summarise repeated training runs of the same method: mean, spread and best over seeds.

One training run is not enough to rank methods: the same recipe has scored 82 and 99 on two runs. Repeats are named
<method>_s1, <method>_s2 ... (see tools/kaggle_jobs.py --seeds); seed 0 has the plain name.

    python tools/multirun.py            # prints the table, writes docs/sim/data/multirun.json
"""
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints" / "mcu"
OUT = ROOT / "docs" / "sim" / "data" / "multirun.json"


def main():
    groups = {}
    for f in sorted(CK.glob("*_grid.json")) + sorted(CK.glob("*_beam.json")):
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if "score_int8" not in d:
            continue
        stem = f.stem.rsplit("_", 1)[0]                      # drop _grid / _beam
        sensor = f.stem.rsplit("_", 1)[1]
        m = re.fullmatch(r"(.+)_s(\d+)", stem)
        base, seed = (m.group(1), int(m.group(2))) if m else (stem, 0)
        groups.setdefault((base, sensor), []).append(dict(seed=seed, int8=d["score_int8"], fp32=d.get("score_fp32"),
                                                          robot=d.get("robot", "biped"), sids=d.get("sids")))
    rows = []
    for (base, sensor), runs in sorted(groups.items()):
        s = [r["int8"] for r in runs]
        rows.append(dict(method=base, sensor=sensor, robot=runs[0]["robot"], n=len(s), mean=round(st.mean(s), 1),
                         sd=round(st.stdev(s), 1) if len(s) > 1 else None, min=min(s), max=max(s),
                         seeds=sorted(r["seed"] for r in runs)))
    rows.sort(key=lambda r: -r["mean"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(note="int8 score over repeated training runs (seeds); sd needs n >= 2", rows=rows), indent=1))
    print(f"{'method':24s} {'sensor':6s} {'robot':10s} {'n':>2s} {'mean':>6s} {'sd':>5s} {'min':>5s} {'max':>5s}")
    for r in rows:
        print(f"{r['method']:24s} {r['sensor']:6s} {r['robot']:10s} {r['n']:2d} {r['mean']:6.1f} {('' if r['sd'] is None else r['sd']):>5} {r['min']:5} {r['max']:5}")


if __name__ == "__main__":
    main()
