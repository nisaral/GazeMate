"""Acceptance checks for the biped twin. Prints the numbers quoted in docs/biped_plan.md.

    python sim/biped/check_twin.py            # all checks, N=20 randomised robots each
    python sim/biped/check_twin.py --n 5      # quick
    python sim/biped/check_twin.py --images   # also save docs/img/biped_twin.png (camera strip)

Controllers on the edge task (all scripted, no learning yet):
    reflex     walk forward; stop when the on-robot edge reflex fires (the safety baseline)
    blind      same, with the edge reflex disabled: shows what the reflex prevents
    oracle     slows and stops using the true toe-to-edge distance. A stand-in for a perfect world
               model: it shows the 7-12 cm early-stop target is physically reachable on this gait.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from biped_env import STOP_BAND, BipedEnv, tuned_gait  # noqa: E402


def run(env, policy, seed):
    obs, info = env.reset(seed=seed)
    done, ret, steps = False, 0.0, 0
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs, info))
        ret += r
        steps += 1
        done = term or trunc
    return info, ret, steps


def walk_checks(n):
    env = BipedEnv(task="walk")
    sp, drift, head, tips = [], [], [], 0
    for i in range(n):
        obs, info = env.reset(seed=1000 + i)
        x0, y0, yaw0 = info["x"], info["y"], info["yaw"]
        info = None
        for _ in range(150):
            obs, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
            if term:
                break
        dx, dy = info["x"] - x0, info["y"] - y0
        fwd = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        side = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        sp.append(fwd / 15 * 100)
        drift.append((abs(side), fwd))
        head.append(abs(math.degrees(math.atan2(math.sin(info["yaw"] - yaw0), math.cos(info["yaw"] - yaw0)))))
        tips += info["tipped"]
    print(f"[walk] scripted gait, {n} randomised robots x 15 s: speed {np.mean(sp):.2f} +- {np.std(sp):.2f} cm/s, "
          f"sideways drift {sum(a for a, _ in drift) / max(1e-6, sum(f for _, f in drift)) * 30:.1f} cm per 30 cm walked, "
          f"heading change {np.median(head):.0f} deg (median, 15 s), tip-overs {tips}/{n}")

    rates = []
    for i in range(min(n, 8)):
        for w in (1.0, -1.0):
            obs, info = env.reset(seed=2000 + i)
            yaw0 = info["yaw"]
            unwrapped, prev = 0.0, yaw0
            for _ in range(100):
                obs, r, term, trunc, info = env.step(np.array([0.0, w]))
                d = math.atan2(math.sin(info["yaw"] - prev), math.cos(info["yaw"] - prev))
                unwrapped += d
                prev = info["yaw"]
            rates.append(unwrapped / 10 * w)
    print(f"[turn] turn-in-place command: {math.degrees(np.mean(rates)):.1f} +- {math.degrees(np.std(rates)):.1f} deg/s "
          f"in the commanded direction")


def tip_sweep(n):
    base = tuned_gait()
    out = []
    for scale in (1.0, 1.5, 2.0, 2.5):
        gp = dict(base, ankle_amp=base["ankle_amp"] * scale)
        env = BipedEnv(task="walk", gait_params=gp)
        tips = sum(run(env, lambda o, i: np.array([1.0, 0.0]), 3000 + k)[0]["tipped"] for k in range(n))
        out.append(f"x{scale}: {tips}/{n}")
    print("[tip] over-tilting the ankles (amplitude x tuned) -> tip-overs: " + ", ".join(out))


def edge_checks(n):
    def reflex(o, i):
        return np.array([0.0 if o[6] > 0.5 else 1.0, 0.0])      # obs[6] = edge-reflex flag

    def oracle(o, i):
        e = i["toe_to_edge"]
        v = float(np.clip((e - 0.09) / 0.08, 0, 1))
        return np.array([v if v > 0.12 else 0.0, 0.0])

    for name, pol, refl in (("reflex", reflex, True), ("blind", lambda o, i: np.array([1.0, 0.0]), False),
                            ("oracle", oracle, True)):
        env = BipedEnv(task="edge", edge_reflex=refl)
        res = [run(env, pol, 4000 + k) for k in range(n)]
        falls = sum(r[0]["fell_off"] for r in res)
        tips = sum(r[0]["tipped"] for r in res)
        fired = sum(r[0]["reflex_events"] > 0 for r in res)
        stops = [r[0]["toe_to_edge"] * 100 for r in res if not r[0]["fell_off"]]
        inband = sum(STOP_BAND[0] * 100 <= s <= STOP_BAND[1] * 100 for s in stops)
        print(f"[edge:{name:6s}] {n} runs: falls {falls}, tip-overs {tips}, reflex fired in {fired}, "
              f"stop margin {np.mean(stops) if stops else float('nan'):.1f} +- {np.std(stops) if stops else 0:.1f} cm, "
              f"in 7-12 cm band {inband}/{n}, mean return {np.mean([r[1] for r in res]):.1f}")


def save_images(path):
    import cv2
    env = BipedEnv(task="edge", render_mode="rgb_array", render_size=(240, 320), randomize=False)
    obs, info = env.reset(seed=4001, options={"pose": (-0.10, 0.0, 0.0)})
    frames, marks = [], []
    want = [0.30, 0.22, 0.16, 0.12, 0.08]          # toe-to-edge distances to snapshot
    for k in range(600):
        if want and info["toe_to_edge"] <= want[0]:
            frames.append(env.render().copy())
            marks.append(info["toe_to_edge"])
            want.pop(0)
        obs, r, term, trunc, info = env.step(np.array([0.6, 0.0]))
        if term or trunc or not want:
            break
    for f, e in zip(frames, marks):
        cv2.putText(f, f"edge {e * 100:.0f} cm", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    strip = np.hstack(frames)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    print("saved", path)


def step_capability(n=6, v=0.5):
    """How big a drop can this biped walk down? Careful walk (half speed), edge reflex off, each lane of the
    step bench. Success = ends upright on the lower level. Sets the STEP_SAFE threshold in biped_env.py."""
    out = []
    for lane, (y, hgt) in enumerate(BipedEnv(task="step").wspec["lanes"]):
        if hgt is None:
            continue
        env = BipedEnv(task="step", edge_reflex=False, episode_s=25)
        ok = tip = 0
        for k in range(n):
            obs, info = env.reset(seed=7000 + k, options={"lane": lane})
            sup0 = info["support"]
            for _ in range(250):
                obs, r, term, trunc, info = env.step(np.array([v, 0.0]))
                if info["tipped"] or info["fell_off"]:
                    break
            up = abs(info["roll"]) < 0.35 and abs(info["pitch"]) < 0.35
            if info["tipped"] or info["fell_off"] or not up:
                tip += 1
            elif info["support"] < sup0 - 0.6 * hgt:
                ok += 1
        out.append((hgt, ok, tip))
        print(f"[step-down] drop {hgt * 100:4.1f} cm: walked down upright {ok}/{n}, tipped/fell {tip}/{n}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--steps", action="store_true", help="only run the step-down capability test")
    a = ap.parse_args()
    if a.steps:
        step_capability()
        sys.exit()
    walk_checks(a.n)
    tip_sweep(min(a.n, 10))
    edge_checks(a.n)
    if a.images:
        save_images(Path(__file__).parents[2] / "docs" / "img" / "biped_twin_camera.png")
