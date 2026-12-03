"""Check the C++ gait engine (firmware/gazemate_walker/gait.h) against the Python reference (sim/biped/gait.py).

Feeds both the same 3000-tick (60 s) sequence of commands, IMU tilts and distance readings, including edge drops,
a tip-over and recovery, and compares the joint targets and reflex states every tick.
    python firmware/gazemate_walker/test/gait_parity.py
    python firmware/gazemate_walker/test/gait_parity.py --plus     # Biped+ (knee servos, tuned gait_plus.json)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "sim" / "biped"))
from biped_env import tuned_gait  # noqa: E402
from gait import GaitEngine  # noqa: E402

rng = np.random.default_rng(0)
N, dt = 3000, 0.02
cmd = np.zeros((N, 2)); tilt = np.zeros((N, 2)); tof = np.full(N, 0.093)
for t in range(N):
    seg = (t // 150) % 6
    cmd[t] = [(1, 0), (1, 0.5), (0, 1), (-0.5, 0), (1, -0.3), (0.3, 0)][seg]
tof[600:760] = 0.30                         # an edge appears ahead
tof[1500:1520] = 2.0                        # a cliff
tilt[2200:2240, 0] = 0.9                    # tipped over
tilt[2600:2900, 1] = 0.12                   # walking up a slope (knee lean)
tilt += rng.normal(0, 0.01, tilt.shape)
tof = tof * (1 + rng.normal(0, 0.02, N))

PLUS = "--plus" in sys.argv
NJ = 6 if PLUS else 4
gp = tuned_gait()
if PLUS:
    gp.update({k: v for k, v in json.loads((ROOT / "sim" / "biped" / "gait_plus.json").read_text()).items() if k != "score"}, knees=True)
py = GaitEngine(gp)
py.calibrate([0.093, 0.092, 0.094, 0.093, 0.0935])
out_py = []
for t in range(N):
    q = py.step(dt, cmd[t, 0], cmd[t, 1], tilt[t, 0], tilt[t, 1], tof[t])
    out_py.append(([np.nan] * NJ if q is None else q) + [float(py.edge), float(py.limp)])
out_py = np.array(out_py)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    np.savetxt(td / "in.txt", np.c_[cmd, tilt, tof], fmt="%.9g")
    (td / "main.cpp").write_text(f"""#include <stdio.h>
#include "{(HERE.parent / 'gait.h').as_posix()}"
int main(){{ GaitEngine g; g.p.period={gp['period']}f; g.p.hip_amp={gp['hip_amp']}f; g.p.ankle_amp={gp['ankle_amp']}f;
  g.p.ankle_phase={gp['ankle_phase']}f; g.p.tof_jump={gp['tof_jump']}f;
  g.p.knees={'true' if PLUS else 'false'}; g.p.knee_crouch={gp.get('knee_crouch', 0)}f; g.p.knee_lift={gp.get('knee_lift', 0)}f;
  g.p.knee_side={gp.get('knee_side', 1)}f; g.p.knee_lean={gp.get('knee_lean', 0)}f;
  float s[5]={{0.093f,0.092f,0.094f,0.093f,0.0935f}}; g.calibrate(s,5);
  FILE* f=fopen("in.txt","r"); FILE* o=fopen("out.txt","w"); float v,w,r,p,d,q[6];
  while(fscanf(f,"%f %f %f %f %f",&v,&w,&r,&p,&d)==5){{ bool ok=g.step(0.02f,v,w,r,p,d,q);
    for(int k=0;k<{NJ};k++) {{ if(ok) fprintf(o,"%.7g ",q[k]); else fprintf(o,"nan "); }}
    fprintf(o,"%d %d\\n",(int)g.edge,(int)g.limp); }}
  fclose(f); fclose(o); return 0; }}
""")
    subprocess.run(["g++", "-O2", "-std=c++11", str(td / "main.cpp"), "-o", str(td / "t.exe")], check=True)
    subprocess.run([str(td / "t.exe")], cwd=td, check=True)
    out_c = np.genfromtxt(td / "out.txt")

bad = np.where((np.abs(np.nan_to_num(out_c[:, :NJ], nan=9) - np.nan_to_num(out_py[:, :NJ], nan=9)) > 1e-3).any(1) | (out_c[:, NJ:] != out_py[:, NJ:]).any(1))[0]
if len(bad): print("first divergence at tick", bad[0], "py", np.round(out_py[bad[0]], 4), "c", np.round(out_c[bad[0]], 4), "| tilt", np.round(tilt[bad[0]], 3), "tof", round(tof[bad[0]], 4))
q_err = np.nanmax(np.abs(out_c[:, :NJ] - out_py[:, :NJ]))
flags = int((out_c[:, NJ:] != out_py[:, NJ:]).sum())
nan_match = bool((np.isnan(out_c[:, 0]) == np.isnan(out_py[:, 0])).all())
print(f"ticks {N} | max joint-target difference {q_err:.2e} rad | reflex-flag mismatches {flags} | limp ticks agree {nan_match}")
print(f"edge events: python {py.edge_events}; limp ticks: {int(np.isnan(out_py[:, 0]).sum())}")
sys.exit(0 if q_err < 1e-3 and flags == 0 and nan_match else 1)
