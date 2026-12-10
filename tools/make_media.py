"""Render the README / social media clips straight from the simulator (no screen recording needed).

    python tools/make_media.py
Writes docs/img/hero_edge.gif (walks to the desk edge and stops), docs/img/hero_tasks.gif (dock, find, follow tape),
docs/img/hero_plus.gif (Biped+ on a slope) and docs/img/social_preview.png (1280x640, for GitHub's social card).
"""
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "biped"))
sys.path.insert(0, str(ROOT / "sim" / "biped" / "mcu"))
import common as K  # noqa: E402
from biped_env import BipedEnv  # noqa: E402

IMG = ROOT / "docs" / "img"
W, H = 480, 300


def font(size):
    for f in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def clip(env, policy, seconds, cam_dist=0.42, elev=-22, azim=135, caption="", fps=15, seed=0, every=None, side=False):
    """Run one episode and render a chase camera at `fps`. policy(obs, info) -> action."""
    r = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.torso_id
    cam.distance, cam.elevation, cam.azimuth = cam_dist, elev, azim
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    frames, o, i = [], *env.reset(seed=seed)
    if side:                                               # fixed side view of the walk ahead, so the motion and the drop show
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        h = i["yaw"]
        cam.lookat[:] = [i["x"] + 0.12 * math.cos(h), i["y"] + 0.12 * math.sin(h), env.wspec["top"] + 0.04]
        cam.azimuth = math.degrees(h) + 70
        cam.distance, cam.elevation = 0.62, -14
    if hasattr(policy, "reset"):
        policy.reset(i)
    per = max(1, round(env.control_hz / fps)) if every is None else every
    sub_frames = max(1, round(fps / env.control_hz))
    f_cap = font(17)
    for k in range(int(seconds * env.control_hz)):
        o, rew, te, tr, i = env.step(policy(o, i))
        for _ in range(sub_frames if k % per == 0 else 0):
            r.update_scene(env.data, camera=cam, scene_option=opt)
            im = Image.fromarray(r.render())
            if caption:
                d = ImageDraw.Draw(im)
                d.rectangle([0, H - 30, W, H], fill=(8, 20, 34))
                d.text((10, H - 26), caption + (f"   ·   {i['outcome']}" if i.get("outcome") else ""), fill=(190, 230, 255), font=f_cap)
            frames.append(np.asarray(im))
        if te or tr:
            break
    for _ in range(fps):                                   # hold the last frame for a second
        frames.append(frames[-1])
    r.close()
    return frames


def expert(task, seed):
    t = K.OracleResidual(task, seed)
    return type("P", (), {"reset": lambda s, i: t.reset(i), "__call__": lambda s, o, i: t(o, i)})()


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    only_card = "--card" in sys.argv
    if not only_card:
        gifs()
    card()


def gifs():
    # 1. desk edge: walk, see the edge, stop in the 7-12 cm band
    env = K.make_env("edge", True)
    fr = clip(env, expert("edge", 1), 25, caption="₹1,800 biped · walks to the desk edge and stops by itself", seed=5003, side=True)
    imageio.mimsave(IMG / "hero_edge.gif", fr, duration=1 / 15, loop=0)
    # 2. task arena: dock, find the red box, follow the tape (camera colour blobs on the robot's own chip)
    allf = []
    for sid, cap, seed in (("dock", "dock on the green pad", 5001), ("seek_box", "find the red box (ignore the ball)", 5002),
                           ("line", "follow the blue tape", 5004)):
        env = K.make_env(sid, True)
        allf += clip(env, expert(env.task, seed), 30, cam_dist=0.55, elev=-35, caption="Task: " + cap + "  (2x speed)", seed=seed, fps=6)
    ims = [Image.fromarray(f).resize((320, 200), Image.LANCZOS) for f in allf[::2]]   # 3 fps of sim time played at 6 = 2x
    pal = ims[len(ims) // 2].quantize(colors=48, method=Image.MEDIANCUT)                # one shared 48-colour palette: ~1.5 MB
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    q[0].save(IMG / "hero_tasks.gif", save_all=True, append_images=q[1:], duration=1000 / 6, loop=0, optimize=True)
    # 3. Biped+ (knee servos) walking up a slope
    env = BipedEnv(task="walk", world="slope", robot="biped_plus", obs_mode="mcu", action_mode="residual", episode_s=12,
                   world_params=dict(slope_deg=8))
    fr = clip(env, lambda o, i: np.zeros(4), 12, azim=90, caption="Biped+ (6 servos): knees lean into an 8° slope", seed=7001)
    imageio.mimsave(IMG / "hero_plus.gif", fr, duration=1 / 15, loop=0)


def card():
    env = K.make_env("edge", True)
    r = mujoco.Renderer(env.model, 480, 480)          # offscreen buffer limit; scaled to 640 below
    env.reset(seed=5003)
    for _ in range(20):
        env.step(np.zeros(4))
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = env.torso_id
    cam.distance, cam.elevation, cam.azimuth = 0.34, -18, 140
    opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    r.update_scene(env.data, camera=cam, scene_option=opt)
    shot = Image.fromarray(r.render()).resize((640, 640), Image.LANCZOS)
    card = Image.new("RGB", (1280, 640), (7, 17, 29))
    card.paste(shot, (640, 0))
    d = ImageDraw.Draw(card)
    d.text((56, 70), "GazeMate", fill=(79, 210, 255), font=font(84))
    lines = ["A ₹1,800 two-legged robot", "that learns to walk, stop at", "edges and do tasks, on a", "15 KB int8 brain on an ESP32."]
    for k, ln in enumerate(lines):
        d.text((60, 200 + 52 * k), ln, fill=(214, 236, 255), font=font(38))
    d.text((60, 450), "World models · RL · MuJoCo · sim-to-real", fill=(141, 176, 207), font=font(26))
    d.text((60, 512), "Play it in your browser →", fill=(255, 179, 71), font=font(26))
    d.text((60, 548), "nisaral.github.io/GazeMate", fill=(255, 179, 71), font=font(26))
    card.save(IMG / "social_preview.png")
    for f in ("hero_edge.gif", "hero_tasks.gif", "hero_plus.gif", "social_preview.png"):
        print(f, round((IMG / f).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
