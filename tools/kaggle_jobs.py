"""Run GazeMate training jobs on Kaggle (CPU or GPU) with the Kaggle CLI.

Each job becomes a private Kaggle script kernel that clones the public repo at a fixed commit, installs the
simulator dependencies, runs one command, and copies its outputs (checkpoints/mcu, checkpoints/wm*, firmware/policies,
data/wm) to /kaggle/working/out, which Kaggle keeps as the kernel output.

    python tools/kaggle_jobs.py push   --commit f7db5d4            # push every job in JOBS
    python tools/kaggle_jobs.py push   --commit f7db5d4 --only distill-grid
    python tools/kaggle_jobs.py status
    python tools/kaggle_jobs.py pull                                # download finished outputs into the repo
    python tools/kaggle_jobs.py push --only wam5-grid --seeds 0,1,2 --account snorlaxx99   # 3 repeats on one account
Repeat runs: --seeds 1,2 pushes "<job>-s1", "<job>-s2" with GAZEMATE_SEED set and "--name X" -> "X_s1" (seed 0 keeps
the plain names), so results never collide; tools/multirun.py then reports mean and spread over the repeats.
Accounts: --account NAME logs in with the token in the env var ACCOUNTS[NAME] (Kaggle's KAGGLE_API_TOKEN login);
without it, whatever account the Kaggle CLI is logged in as (kaggle config view).
Pulling never overwrites: a file that would change is first moved to checkpoints/archive/<time>/.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/nisaral/GazeMate.git"
PIP = "mujoco gymnasium stable-baselines3 opencv-python-headless"

# Kaggle accounts this machine can use: name -> environment variable holding that account's API token
ACCOUNTS = {"shrekk3": "KAGGLE_API_TOKEN", "jackobperalta": "KAGGLE_API_TOKEN_1", "snorlaxx99": "KAGGLE_API_TOKEN_2"}


def use_account(name):
    import os
    var = ACCOUNTS[name]
    if not os.environ.get(var):
        raise SystemExit(f"account {name}: environment variable {var} is not set")
    os.environ["KAGGLE_API_TOKEN"] = os.environ[var]
    os.environ["KAGGLE_USERNAME"] = name
    empty = Path(tempfile.gettempdir()) / "gazemate_kaggle_empty"   # hide ~/.kaggle/kaggle.json so the token wins
    empty.mkdir(exist_ok=True)
    os.environ["KAGGLE_CONFIG_DIR"] = str(empty)


def expand(only, seeds):
    """Job names for the requested seeds: seed 0 -> 'job', seed k -> 'job-sk'."""
    names = [n for n in JOBS if not only or n in only]
    return [n if sd == 0 else f"{n}-s{sd}" for n in names for sd in seeds]


def job(name):
    """(command, gpu) for a job name, including seeded repeats 'job-sK'."""
    import re
    m = re.fullmatch(r"(.+)-s(\d+)", name)
    if not m or m.group(1) not in JOBS:
        return JOBS[name]
    base, sd = m.group(1), int(m.group(2))
    cmd, gpu = JOBS[base]
    cmd = re.sub(r"--name (\S+)", lambda mm: f"--name {mm.group(1)}_s{sd}", cmd)
    return f"GAZEMATE_SEED={sd} {cmd}", gpu


# name: (command, gpu)
JOBS = {
    "distill-grid": ("python -u sim/biped/mcu/distill.py --grid --iters 6 --eps 12 --procs 4 --eval-n 20", False),
    "distill-beam": ("python -u sim/biped/mcu/distill.py --iters 6 --eps 12 --procs 4 --eval-n 20", False),
    "ppo-res-grid": ("python -u sim/biped/mcu/ppo_res.py --grid --steps 1500000 --n-envs 4 --eval-n 20", False),
    "ppo-res-beam": ("python -u sim/biped/mcu/ppo_res.py --steps 1500000 --n-envs 4 --eval-n 20", False),
    "ars-grid": ("python -u sim/biped/mcu/ars.py --grid --iters 300 --dirs 16 --top 8 --procs 4 --eval-n 20", False),
    "ars-beam": ("python -u sim/biped/mcu/ars.py --iters 300 --dirs 16 --top 8 --procs 4 --eval-n 20", False),
    # world-model-trained actors (GPU for the model, 4 CPUs for the rollouts)
    "wm-tdmpc-grid": ("python -u sim/biped/mcu/wm_actor.py --method tdmpc --grid --rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --procs 4 --eval-n 20", True),
    "wm-jepa-grid": ("python -u sim/biped/mcu/wm_actor.py --method jepa --grid --rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --procs 4 --eval-n 20", True),
    "wm-dreamer-grid": ("python -u sim/biped/mcu/wm_actor.py --method dreamer --grid --rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --procs 4 --eval-n 20", True),
    # 2025-26 methods: FastTD3 / FastSAC-FlashSAC / CrossQ off-policy, flow-matching teacher -> student, Sigma-LeWM-style JEPA
    "op-td3-grid": ("python -u sim/biped/mcu/offpolicy.py --algo td3 --grid --steps 800000 --envs 4 --eval-n 20", True),
    "op-sac-grid": ("python -u sim/biped/mcu/offpolicy.py --algo sac --grid --steps 800000 --envs 4 --eval-n 20", True),
    "op-crossq-grid": ("python -u sim/biped/mcu/offpolicy.py --algo crossq --grid --steps 800000 --envs 4 --eval-n 20", True),
    "flow-grid": ("python -u sim/biped/mcu/flow_distill.py --grid --teacher-rounds 4 --student-rounds 4 --eps 12 --procs 4 --eval-n 20", True),
    "wm-jepasigma-grid": ("python -u sim/biped/mcu/wm_actor.py --method jepa_sigma --grid --rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --procs 4 --eval-n 20", True),
    # world model as teacher: MPPI planning in a TD-MPC2-style latent model, distilled (DAgger) into the tiny student
    "wmteacher-grid": ("python -u sim/biped/mcu/wm_teacher.py --grid --wm-rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --dagger-iters 5 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wmteacher2-grid": ("python -u sim/biped/mcu/wm_teacher.py --grid --name wmteacher2 --horizon 20 --structured --event-replay --teacher-eps 8 --wm-rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --dagger-iters 5 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    # world-action model: joint flow matching over future sensors + actions, return-conditioned, distilled
    "wam-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 20000 --refine-iters 4000 --dagger-iters 5 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    # v3 / v2 after the edge replay: crisp stop decisions and a stop-hold input; WAM with FiLM conditioning, no spin
    "wmteacher3-grid": ("python -u sim/biped/mcu/wm_teacher.py --grid --name wmteacher3 --horizon 20 --structured --event-replay --best-plan --hold-feature --teacher-eps 8 --wm-rounds 5 --eps 16 --model-steps 8000 --actor-steps 6000 --dagger-iters 5 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam2-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam2 --film --zero-noise --spin-cost 0.5 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 5 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam3-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam3 --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam3-beam": ("python -u sim/biped/mcu/wam_teacher.py --name wam3 --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam-res-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam_res --res-obs --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam-cam-beam": ("python -u sim/biped/mcu/wam_teacher.py --name wam_cam --cam-edge --res-obs --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam4-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam4 --train-v2 --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wamplus-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wamplus --train-v2 --robot biped_plus --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wamplus-beam": ("python -u sim/biped/mcu/wam_teacher.py --name wamplus --robot biped_plus --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wamplus-v2-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wamplus_v2 --train-v2 --wam-hidden 768 --robot biped_plus --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 50000 --refine-iters 8000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wamt-dock": ("python -u sim/biped/mcu/wam_teacher.py --grid --sids dock --name wamt_dock --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 40 --teacher-eps 15 --horizon 15 --fit-iters 30000 --refine-iters 5000 --dagger-iters 5 --dagger-eps 30 --procs 4 --eval-n 20 --teacher-eval-n 10", False),
    "wamt-pushbox": ("python -u sim/biped/mcu/wam_teacher.py --grid --sids pushbox --name wamt_pushbox --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 40 --teacher-eps 15 --horizon 15 --fit-iters 30000 --refine-iters 5000 --dagger-iters 5 --dagger-eps 30 --procs 4 --eval-n 20 --teacher-eval-n 10", False),
    "wamt-follow": ("python -u sim/biped/mcu/wam_teacher.py --grid --sids follow --name wamt_follow --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 40 --teacher-eps 15 --horizon 15 --fit-iters 30000 --refine-iters 5000 --dagger-iters 5 --dagger-eps 30 --procs 4 --eval-n 20 --teacher-eval-n 10", False),
    "wamt-dodge": ("python -u sim/biped/mcu/wam_teacher.py --grid --sids dodge --name wamt_dodge --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 40 --teacher-eps 15 --horizon 15 --fit-iters 30000 --refine-iters 5000 --dagger-iters 5 --dagger-eps 30 --procs 4 --eval-n 20 --teacher-eval-n 10", False),
    # task arena brains learned straight from the expert (the WAM planner's 1.5 s horizon is too short for these tasks)
    "taskbc-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock,pushbox,follow,dodge --name taskbc --hidden 128 --epochs 80 --iters 12 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc-big-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock,pushbox,follow,dodge --name taskbc_big --hidden 192 --epochs 100 --iters 15 --eps 100 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc-plus-big-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock,pushbox,follow,dodge --robot biped_plus --name taskbc_plus_big --hidden 192 --epochs 100 --iters 15 --eps 100 --beta0 0.5 --procs 4 --eval-n 20", True),
    "wam5-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam5 --train-v2 --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    # 8-task brains (4 new tasks: patrol then home, find red box, find orange ball, follow tape) + the original 4
    "taskbc8-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8 --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8p-grid": ("GAZEMATE_CAM_TASKS=push python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8p --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),   # camera-only push expert
    "taskbc8pd-grid": ("GAZEMATE_CAM_TASKS=push,dodge python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8pd --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),   # camera-only push + dodge experts
    "taskbc8-beam": ("python -u sim/biped/mcu/distill.py --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8 --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8w-beam": ("python -u sim/biped/mcu/distill.py --lens wide --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8w --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),   # 160 deg camera lens
    # smaller 8-task brains (wide lens, Rs 200 sensor): 4x and 9x fewer multiply-adds than taskbc8w (192 wide)
    "taskbc8ws-beam": ("python -u sim/biped/mcu/distill.py --lens wide --refit --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8ws --hidden 96 --epochs 150 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8wt-beam": ("python -u sim/biped/mcu/distill.py --lens wide --refit --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8wt --hidden 64 --epochs 200 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    # world-model walking brains on the current simulator: wam3 again (baseline), and wam6 = twice the expert runs in
    # the world model's data + predicting sensor changes instead of absolute readings (--res-obs). Run with --seeds 0,1,2
    "wam3r-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam3r --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 6 --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    "wam6-grid": ("python -u sim/biped/mcu/wam_teacher.py --grid --name wam6 --film --zero-noise --spin-cost 0.5 --ensemble 4 --student-hidden 96 --qat-epochs 20 --data-rounds 3 --eps 16 --teacher-eps 12 --res-obs --horizon 15 --fit-iters 40000 --refine-iters 6000 --dagger-iters 6 --dagger-eps 12 --procs 4 --eval-n 20 --teacher-eval-n 10", True),
    # scripted moves and turn-by-angle (sim/biped/moves.py), MK 3.1 and Biped+, 20 randomised robots each (CPU only)
    "moves-check": ("python -u sim/biped/check_moves.py --n 20 --procs 4 --coast 0.3,0.4,0.6,0.7", False),
    "taskbc8wb-beam": ("python -u sim/biped/mcu/distill.py --lens wide --ball --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8wb --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),   # + ball position and velocity inputs
    "taskbc8-cam-beam": ("python -u sim/biped/mcu/distill.py --cam-edge --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8_cam --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8-plus-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --robot biped_plus --name taskbc8_plus --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8-plus-beam": ("python -u sim/biped/mcu/distill.py --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --robot biped_plus --name taskbc8_plus --hidden 192 --epochs 100 --iters 15 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    # bigger 8-task students (more expert data, 256 wide): camera-only dock / patrol / line experts since Dec 2026
    "taskbc8-big-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --name taskbc8_big --hidden 256 --epochs 100 --iters 18 --eps 80 --beta0 0.5 --procs 4 --eval-n 20", True),
    "taskbc8-plus-big-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock8,pushbox8,follow8,dodge8,patrol_dock,seek_box,seek_ball,line --robot biped_plus --name taskbc8_plus_big --hidden 256 --epochs 100 --iters 18 --eps 80 --beta0 0.5 --procs 4 --eval-n 20", True),
    # GPU physics (MuJoCo MJX): robust gait tuning on 2048 randomised robots per generation, checked in the CPU sim
    "mjx-gait": ("pkgs=$(pip list --format=freeze | grep -iE '^jax' | cut -d= -f1); [ -z \"$pkgs\" ] || pip uninstall -y -q $pkgs; pip install -q 'jax[cuda12]' mujoco-mjx && pip list | grep -iE 'jax|mujoco' && python -u sim/biped/mjx_gait.py --robot biped --pop 64 --robots 32 --iters 30 --seconds 10 --check-n 20", True),
    "mjx-gait-plus": ("pkgs=$(pip list --format=freeze | grep -iE '^jax' | cut -d= -f1); [ -z \"$pkgs\" ] || pip uninstall -y -q $pkgs; pip install -q 'jax[cuda12]' mujoco-mjx && pip list | grep -iE 'jax|mujoco' && python -u sim/biped/mjx_gait.py --robot biped_plus --pop 64 --robots 32 --iters 30 --seconds 10 --check-n 20", True),
    "taskbc-plus-grid": ("python -u sim/biped/mcu/distill.py --grid --sids dock,pushbox,follow,dodge --robot biped_plus --name taskbc_plus --hidden 128 --epochs 80 --iters 12 --eps 60 --beta0 0.5 --procs 4 --eval-n 20", True),
    # camera world model (DINO-WM style): frozen DINOv2 on the robot's camera, edge range + foresight + camera students
    "camwm-grid": ("python -u sim/biped/mcu/cam_wm.py --eps 24 --procs 4 --horizon 15 --wm-iters 30000 --dagger-iters 4 --dagger-eps 6 --eval-n 20", True),
    "cpg-grid": ("python -u sim/biped/mcu/baseline.py --grid --eval-n 20", False),
    "cpg-beam": ("python -u sim/biped/mcu/baseline.py --eval-n 20", False),
    # laptop-side PPO baselines for the Dream Lab table
    "ppo-study": ("python -u sim/biped/train_ppo_biped.py --task patrol --world study_table --mode command --steps 300000 --n-envs 4 --eval-n 10", False),
    "ppo-bed": ("python -u sim/biped/train_ppo_biped.py --task patrol --world bed --mode command --steps 300000 --n-envs 4 --eval-n 10", False),
    "ppo-goto": ("python -u sim/biped/train_ppo_biped.py --task goto --world study_table --mode command --detector --steps 300000 --n-envs 4 --eval-n 10", True),
}

RUN = r'''import os, shutil, subprocess, sys, time
t0 = time.time()
def sh(c):
    print("$", c, flush=True)
    subprocess.run(c, shell=True, check=True)
sh("pip install -q {pip}")
sh("git clone -q {repo} /tmp/g && cd /tmp/g && git checkout -q {commit}")
os.chdir("/tmp/g")
os.environ["MUJOCO_GL"] = "egl"
try:
    sh({cmd!r})
finally:
    out = "/kaggle/working/out"
    os.makedirs(out, exist_ok=True)
    for f in os.listdir("sim/biped"):
        if f.startswith("gait_mjx_"):
            os.makedirs(os.path.join(out, "sim/biped"), exist_ok=True)
            shutil.copy(os.path.join("sim/biped", f), os.path.join(out, "sim/biped", f))
    for d in ["checkpoints/mcu", "firmware/policies", "data/wm"]:
        if os.path.isdir(d):
            shutil.copytree(d, os.path.join(out, d), dirs_exist_ok=True)
    for f in os.listdir("checkpoints") if os.path.isdir("checkpoints") else []:
        if f.startswith("wm_") or f.startswith("ppo_biped_"):
            os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
            shutil.copy(os.path.join("checkpoints", f), os.path.join(out, "checkpoints", f))
    print("done in", round((time.time() - t0) / 60, 1), "min", flush=True)
'''


def user(tries=5):
    import os
    import time
    if os.environ.get("KAGGLE_USERNAME"):          # token-only login (KAGGLE_API_TOKEN): config view shows no username
        return os.environ["KAGGLE_USERNAME"]
    for k in range(tries):                       # the CLI occasionally fails transiently; retry before giving up
        out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "username" in line:
                return line.split(":", 1)[1].strip()
        time.sleep(10 * (k + 1))
    raise SystemExit("kaggle CLI is not logged in")


def slug(name):
    return f"gazemate-{name}"


def push(commit, names):
    u = user()
    for name in names:
        cmd, gpu = job(name)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "run.py").write_text(RUN.format(pip=PIP, repo=REPO, commit=commit, cmd=cmd))
            meta = dict(id=f"{u}/{slug(name)}", title=slug(name), code_file="run.py", language="python", kernel_type="script",
                        is_private=True, enable_gpu=gpu, enable_internet=True, dataset_sources=[], competition_sources=[],
                        kernel_sources=[])
            if gpu:
                meta["machine_shape"] = "NvidiaTeslaT4"
            (td / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
            r = subprocess.run(["kaggle", "kernels", "push", "-p", str(td)], capture_output=True, text=True)
            print(f"{name:14s} {'GPU' if gpu else 'CPU'} -> {(r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else r.returncode}")


def status(names):
    u = user()
    for name in names:
        r = subprocess.run(["kaggle", "kernels", "status", f"{u}/{slug(name)}"], capture_output=True, text=True)
        print(f"{name:14s} {(r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else '?'}")


def _safe_copy(src, dst_root, stamp):
    """Copy a tree into the repo; any existing file that would change is first moved to checkpoints/archive/<stamp>/."""
    import filecmp
    for f in Path(src).rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        dst = dst_root / rel
        if dst.exists() and not filecmp.cmp(f, dst, shallow=False):
            keep = dst_root / "checkpoints" / "archive" / stamp / rel
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), keep)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)


def pull(names):
    u = user()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in names:
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(["kaggle", "kernels", "output", f"{u}/{slug(name)}", "-p", td], capture_output=True, text=True)
            src = Path(td) / "out"
            if not src.exists():
                print(f"{name:14s} no output yet")
                continue
            _safe_copy(src, ROOT, stamp)
            log = sorted(Path(td).glob("*.log"))
            print(f"{name:14s} pulled" + (f" (log {log[0].name})" if log else ""))
            if log:
                shutil.copy(log[0], ROOT / "checkpoints" / "mcu" / f"kaggle_{name}.log")


def _status(u, name):
    r = subprocess.run(["kaggle", "kernels", "status", f"{u}/{slug(name)}"], capture_output=True, text=True)
    t = (r.stdout + r.stderr)
    for k in ("COMPLETE", "ERROR", "RUNNING", "QUEUED", "CANCEL"):
        if k in t:
            return k
    return "MISSING"


def publish(name):
    """Rebuild the Dream Lab's on-robot leaderboard + live brains from the pulled results and push them."""
    venv = [p for p in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python") if p.exists()]
    py = str(venv[0]) if venv else sys.executable          # the simulator imports need the project's own packages
    try:
        subprocess.run([py, "sim/biped/mcu/leaderboard.py"], cwd=ROOT, check=True, capture_output=True)
        subprocess.run([py, "-c", "import sys; sys.path.insert(0, 'sim/biped'); import export_live as E; E.brains()"],
                       cwd=ROOT, check=True, capture_output=True)
        subprocess.run(["git", "add", "docs/sim/data/mcu.json", "docs/sim/live/brains.json"], cwd=ROOT, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
            subprocess.run(["git", "commit", "-q", "-m", f"Dream Lab: add {name} results"], cwd=ROOT, check=True)
            subprocess.run(["git", "pull", "-q", "--rebase", "--autostash"], cwd=ROOT, check=True)   # the firmware workflow pushes binaries too
            subprocess.run(["git", "push", "-q"], cwd=ROOT, check=True)
            print(f"[queue] published {name} to the Dream Lab", flush=True)
    except subprocess.CalledProcessError as e:
        print(f"[queue] publish failed for {name}: {e}", flush=True)


def queue(commit, names, every=180):
    """Push each job when a Kaggle slot frees up; pull outputs as jobs finish. Only API calls run locally."""
    import time
    u = user()
    pending, pulled = list(names), set()
    while True:
        for name in list(pending):
            st = _status(u, name)
            if st != "MISSING":                          # already pushed earlier (running, queued or finished)
                pending.remove(name)
                continue
            push(commit, [name])
            if _status(u, name) in ("RUNNING", "QUEUED"):
                pending.remove(name)
        done_all = True
        for name in names:
            if name in pulled:
                continue
            st = _status(u, name)
            if st in ("COMPLETE", "ERROR"):
                pull([name])
                pulled.add(name)
                print(f"[queue] {name}: {st}", flush=True)
                if st == "COMPLETE":
                    publish(name)
            else:
                done_all = False
        if not pending and done_all:
            print("[queue] all jobs finished and pulled", flush=True)
            return
        print(f"[queue] waiting: to push {pending}, running {[n for n in names if n not in pulled and n not in pending]}", flush=True)
        time.sleep(every)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "pull", "queue"])
    ap.add_argument("--commit", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--seeds", default="0", help="comma-separated training seeds, e.g. 0,1,2")
    ap.add_argument("--account", default="", help="one of " + ", ".join(ACCOUNTS))
    a = ap.parse_args()
    if a.account:
        use_account(a.account)
    only = [x for x in a.only.split(",") if x]
    names = expand(only, [int(x) for x in a.seeds.split(",")])
    head = lambda: a.commit or subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if a.action == "push":
        push(head(), names)
    elif a.action == "status":
        status(names)
    elif a.action == "queue":
        queue(head(), names)
    else:
        pull(names)
