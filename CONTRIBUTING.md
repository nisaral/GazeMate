# Contributing to GazeMate

Thanks for helping! You don't need a robot to contribute: almost everything runs in the simulator.

## Ways to help

| You have | You could |
|---|---|
| 10 minutes | Try the [live simulator](https://nisaral.github.io/GazeMate/sim/play/) and report anything confusing or broken |
| A laptop | Add a world or a task, improve an expert, train a better brain |
| The parts (~₹1,800) | Build one, run the 22 s twin test, and share the log: real data is what the project needs most |
| A 3D printer | Print the parts in `cad/stl/` and report what didn't fit |

Issues labelled [good first issue](https://github.com/nisaral/GazeMate/labels/good%20first%20issue) are small and self-contained.

## Set up (5 minutes)

```bash
git clone https://github.com/nisaral/GazeMate && cd GazeMate
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # simulator + tests (training also needs requirements.txt)
pytest tests -q                                        # should pass in a few seconds
```

## Where things live

| Folder | What |
|---|---|
| `sim/biped/biped_env.py` | The MuJoCo robot, sensors (camera blobs, ToF grid), tasks and rewards |
| `sim/biped/worlds.py` | Desks, rooms, arenas: add a world here and register it in `WORLDS` |
| `sim/biped/controllers.py` | Experts the brains learn from (they may only use what the robot can sense; see below) |
| `sim/biped/mcu/` | Training (`distill.py`, `wam_teacher.py`), scenarios (`common.py`), int8 export (`export.py`) |
| `firmware/gazemate_walker/` | ESP32-CAM firmware: gait, sensors, camera blobs, phone page, brain runtime |
| `docs/` | The website: Dream Lab, live sim, flasher, brains, build guides |
| `cad/` | Printable parts and the full-robot model |
| `tools/` | Kaggle training jobs, brain packaging, media |

## Rules that keep sim and robot in sync

The same int8 brain runs in the simulator and on the ESP32, so the two must agree exactly on what the brain sees.

1. **Brain inputs:** the order in `BipedEnv._obs` / `_arena_obs` must match `buildObs()` in `gazemate_walker.ino`.
   If you change one, change the other. `tests/test_brains.py` checks the camera slot table and blob memory.
2. **Experts must be copyable:** a brain can only learn what it can observe. An expert may use the simulator's ground
   truth to *pick* a target, but its moment-to-moment actions should follow from the camera blobs, ToF grid, IMU and gait
   state. (Line-following and patrol failed for exactly this reason until December 2026.)
3. **Report honest numbers:** use `K.evaluate` (fixed seeds 5000+, 20 runs per scenario) and report int8 results.
   Repeat runs with `GAZEMATE_SEED` vary a lot; include the spread, not only your best run.

## Adding a task (example)

1. Add the task name to `ARENA` and its two camera objects to `BLOBS` in `biped_env.py`, with a reward and outcome in `_arena_reward`.
2. Add an expert branch in `Oracle._arena` (`controllers.py`) and a scenario in `SCENARIOS_TASKS8` (`mcu/common.py`).
3. Mirror any new camera slot in the firmware's `SLOT` table, and add a button to `page.h`.
4. Check the expert first: it should succeed on at least 15/20 seeds before you train a student on it.

## Pull requests

- Keep each PR to one change, and say what you measured (before → after, with seeds).
- `pytest tests -q` must pass. CI also builds all four firmware variants.
- Don't commit large checkpoints. Brains for the website go in `docs/brains/` via `tools/make_brains.py`.

By contributing you agree your work is released under the MIT license and that you follow the [code of conduct](CODE_OF_CONDUCT.md).
