"""Build docs/sim/data/tasks.json for the Dream Lab's task-arena card: success counts per task for the expert (which
reads exact positions from the simulator) and the best trained task brains, all on the same 20 evaluation runs.

    python tools/tasks_data.py
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "biped" / "mcu"))
sys.path.insert(0, str(ROOT / "sim" / "biped"))
CK = ROOT / "checkpoints" / "mcu"
TASKS = [("dock", "Dock"), ("pushbox", "Push box"), ("follow", "Follow"), ("dodge", "Dodge")]
BRAINS = [("taskbc", "Task brain (MK 3.1)"), ("taskbc_big", "Task brain, large (MK 3.1)"), ("taskbc_plus_big", "Task brain, large (Biped+)")]
N = 20


def _expert(args):
    sid, k = args
    import common as K
    env = K.make_env(sid, True)
    o, i = env.reset(seed=5000 + k)
    t = K.OracleResidual(env.task, 5000 + k)
    t.reset(i)
    done = False
    while not done:
        o, r, te, tr, i = env.step(t(o, i))
        done = te or tr
    return sid, env.outcome == K.TASK_OK[env.task]


def main():
    with Pool(8) as p:
        res = p.map(_expert, [(sid, k) for sid, _ in TASKS for k in range(N)])
    series = [dict(name="Expert (cheats: exact positions)", ok=[sum(ok for s, ok in res if s == sid) for sid, _ in TASKS], n=[N] * len(TASKS))]
    for stem, name in BRAINS:
        f = CK / f"{stem}_grid.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        ok, n = [], []
        for sid, _ in TASKS:
            h = d["int8"].get(sid)
            if h is None:
                ok.append(None); n.append(N); continue
            a, b = h.split()[-1].split("/")
            ok.append(int(a)); n.append(int(b))
        series.append(dict(name=name, ok=ok, n=n, flash=f"{d['cost']['flash_kb']} KB"))
    out = dict(tasks=[dict(id=s, label=l) for s, l in TASKS], series=series,
               note="int8 brains on the ESP32 maths, 20 runs per task, same seeds for every brain. Camera = on-chip colour blobs.")
    (ROOT / "docs" / "sim" / "data" / "tasks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
