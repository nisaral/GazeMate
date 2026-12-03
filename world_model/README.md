# World model (Phase 7)

Dreamer-style RSSM world model for GazeMate: `collect.py`, `train_wm.py`, `train_actor.py`, `plan_cem.py`, `rssm.py`.

Plan:
1. **Collect data** from `GazeMateEnv(render_mode="rgb_array")` + real robot rosbags: `(image_t, action_t, image_t+1)`.
2. **Encoder**: small CNN → latent `z` (64×64 input).
3. **Dynamics**: GRU/RSSM `h_t+1 = f(h_t, z_t, a_t)`, decoder reconstructs the next view; reward head predicts target centring.
4. **Imagination planning**: CEM over action sequences in latent space (MPC), and/or train an actor-critic in imagination (Dreamer-style).
5. **Compare** with PID and PPO (see `docs/roadmap.md`).

Code lands here in Phase 7.
