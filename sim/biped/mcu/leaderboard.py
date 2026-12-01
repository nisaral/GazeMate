"""Build docs/sim/data/mcu.json (the Dream Lab's on-robot leaderboard) from checkpoints/mcu/*.json reports.

Methods without a finished report are listed with their status, so the page always shows the full field.
    python sim/biped/mcu/leaderboard.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CK, OUT = ROOT / "checkpoints" / "mcu", ROOT / "docs" / "sim" / "data" / "mcu.json"
FIELD = [  # (report stem, name, family, year, sensor)
    ("cpg_grid", "Tuned gait + reflexes (no network)", "reference", 2026, "8x8 ToF"), ("cpg_beam", "Tuned gait + reflexes (no network)", "reference", 2026, "1 beam"),
    ("distill_grid", "Teacher-student (DAgger)", "imitation", 2011, "8x8 ToF"), ("distill_beam", "Teacher-student (DAgger)", "imitation", 2011, "1 beam"),
    ("flowstudent_grid", "Flow-matching teacher -> student", "flow matching + on-policy distillation", 2026, "8x8 ToF"),
    ("wmteacher_grid", "World-model planner teacher -> student", "world model (MPPI planning) + distillation", 2026, "8x8 ToF"),
    ("wmteacher2_grid", "World-model planner teacher v2 -> student", "world model (MPPI planning) + distillation", 2026, "8x8 ToF"),
    ("wam_grid", "World-action model teacher -> student", "world-action model (joint future + action flow) + distillation", 2026, "8x8 ToF"),
    ("wmteacher3_grid", "World-model planner teacher v3 -> student", "world model (MPPI planning) + distillation", 2026, "8x8 ToF"),
    ("wam2_grid", "World-action model v2 teacher -> student", "world-action model (joint future + action flow) + distillation", 2026, "8x8 ToF"),
    ("wam3_grid", "World-action model v3 teacher -> student", "world-action model (joint future + action flow) + distillation", 2026, "8x8 ToF"),
    ("ppo_res_grid", "PPO (residual)", "model-free RL", 2017, "8x8 ToF"), ("ppo_res_beam", "PPO (residual)", "model-free RL", 2017, "1 beam"),
    ("td3_grid", "FastTD3-style", "off-policy RL", 2025, "8x8 ToF"), ("sac_grid", "FastSAC / FlashSAC-style", "off-policy RL", 2026, "8x8 ToF"),
    ("crossq_grid", "CrossQ", "off-policy RL", 2024, "8x8 ToF"),
    ("ars_grid", "ARS (linear)", "random search", 2018, "8x8 ToF"), ("ars_beam", "ARS (linear)", "random search", 2018, "1 beam"),
    ("tdmpc_grid", "TD-MPC2 actor", "world model", 2024, "8x8 ToF"), ("jepa_grid", "JEPA actor", "world model", 2025, "8x8 ToF"),
    ("jepa_sigma_grid", "JEPA-Sigma actor", "world model", 2026, "8x8 ToF"), ("dreamer_grid", "Dreamer-lite (GRU memory)", "world model", 2023, "8x8 ToF"),
]
SCEN = ["edge", "step", "rough", "study", "bed", "room"]


def main():
    rows = []
    for stem, name, fam, year, sensor in FIELD:
        f = CK / f"{stem}.json"
        if f.exists():
            r = json.loads(f.read_text())
            rows.append(dict(name=name, family=fam, year=year, sensor=sensor, status="done", cost=r.get("cost"),
                             score_fp32=r.get("score_fp32"), score_int8=r.get("score_int8", r.get("score_fp32")),
                             fp32=r.get("fp32"), int8=r.get("int8", r.get("fp32")), minutes=r.get("minutes"),
                             teacher_score=r.get("teacher_score")))
        else:
            rows.append(dict(name=name, family=fam, year=year, sensor=sensor, status="training on Kaggle"))
    rows.sort(key=lambda r: (r["status"] != "done", -(r.get("score_int8") or -1e9)))
    OUT.write_text(json.dumps(dict(scenarios=SCEN, methods=rows,
                                   note="score = successes - 2 x falls - tip-overs over 6 scenarios x 20 runs"), indent=1))
    print(f"{sum(r['status'] == 'done' for r in rows)}/{len(rows)} methods done -> {OUT}")


if __name__ == "__main__":
    main()
