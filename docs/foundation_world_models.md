# Foundation world models (Cosmos and friends): what fits GazeMate, and how to benchmark them

Written Dec 2026. Our own world-action model (WAM v3) tops the board, but it has one hard limit: it only "sees"
through the 8×8 distance sensor, so it can't foresee an edge before that sensor does. Big pretrained world models
work on **camera video**, and the ESP32-CAM has a camera that looks 25° down from 12.6 cm up, far past where the
distance sensor reaches. That's the real reason to look at them.

## The candidates

| Model | What it is | Runs where | Fit for GazeMate |
|---|---|---|---|
| **NVIDIA Cosmos Predict 2.5** (2B / 14B) | Video diffusion world model: given frames (+ text / actions), generates the future video | 2B needs ~48 GB GPU memory for inference, 80 GB to fine-tune (community reports; check NVIDIA's model matrix) | Too big for Kaggle (T4, 16 GB). Useful only on a rented A100/H100, as a **data factory**: turn sim clips into realistic camera footage or invent new scenes |
| **Cosmos Transfer** | Sim render / depth / edges → photoreal video | Same class of GPU | Sim-to-real for the camera: make the sim's camera frames look like the real OV2640's |
| **Cosmos Reason** | Vision-language model that reasons about physics | ~16 GB in 4-bit | A laptop-side "brain" (plan B2) that can say "that's a desk edge" or "the mug is behind the laptop". Not a world model for control |
| **V-JEPA 2 / V-JEPA 2-AC** (Meta) | Self-supervised video encoder; the AC version plans in its latent space | ViT-L encoder fits a T4 | Frozen encoder for camera features; the planning idea matches ours |
| **DINO-WM** | Frozen DINOv2 features + a small learned dynamics model, plans in feature space | DINOv2-small fits easily | The cheapest strong camera world model to try. Closest to what we can actually train |
| **GR00T Dreams / DreamGen** (NVIDIA) | Generate videos with a world model, recover actions with an inverse model, train a policy | Needs Cosmos-class GPUs | Same idea as our teacher → student, at foundation scale |
| **ResWAM** (Nov 2026 paper) | A world-action model that predicts what *changes*, not the whole next observation | Small | A direct upgrade idea for our own WAM: cheap to test |

None of these run on the ESP32. As with everything so far, the big model is a **teacher** on the laptop or Kaggle,
and the robot runs a distilled student. A camera student is possible: a tiny int8 CNN on 96×96 frames fits the
ESP32-S3.

## The benchmark: a world-model track

Today we only score the student a world model teaches. The new track scores the world models themselves on the
same held-out sim runs (benchmark v2 seeds), then the students they teach.

1. **Prediction:** error of the predicted future at 0.5 / 1 / 1.5 s, measured on what matters (the drop ahead, the
   robot's motion), not pixels.
2. **Edge foresight:** how many seconds before the drop the model's prediction first shows it. WAM v3 sees it
   about 0.6 s after the grid does; a camera model should see it before.
3. **Downstream:** distil each into the same small student and score it on benchmark v2 (v1, training and held-out
   suites).
4. **Cost:** GPU memory, time per prediction, and whether it can run on the laptop live (plan B2).

Contestants, in order of cost:

| # | Contestant | Sensor | Hardware |
|---|---|---|---|
| 1 | WAM v3 (ours, current) | 8×8 distance | baseline |
| 2 | ResWAM-style WAM v4 (predict changes) | 8×8 distance | Kaggle T4 |
| 3 | DINO-WM-style: frozen DINOv2-small + small dynamics | camera | Kaggle T4 |
| 4 | Frozen V-JEPA 2 encoder + small dynamics | camera | Kaggle T4 |
| 5 | Camera + distance fused (best of 3/4 + WAM) | both | Kaggle T4 |
| 6 | Cosmos Predict 2.5 2B, LoRA fine-tuned on our sim clips | camera | rented 80 GB GPU (paid) |
| 7 | Cosmos Reason as a laptop planner | camera | laptop GPU / T4, 4-bit |

The sim already renders the robot's camera (`eye`, OV2640 settings, with exposure, noise and JPEG artefacts), so
contestants 3–5 need no new simulator work, only a dataset of frames.

## Hardware implications

- **Camera students on the chip:** a 96×96 grayscale int8 CNN is ~20–60 KB and a few ms per frame on the ESP32-S3,
  within budget if it runs at 5–10 Hz beside the 10 Hz control loop.
- **Laptop in the loop (plan B2):** stream camera frames over Wi-Fi to the laptop, run DINO-WM / V-JEPA / Cosmos
  Reason there, send back high-level commands. Adds ~100–200 ms of latency, so the on-chip student and reflexes
  must keep owning safety.
- **Cosmos itself** never touches the robot. Its value is synthetic training data and sim-to-real image transfer.

## Suggested order

1. ResWAM-style v4 (cheap, same sensor, direct comparison with v3).
2. DINO-WM-style camera model + the foresight metric: answers "does the camera fix the edge problem?"
3. V-JEPA 2 encoder variant, then fusion.
4. Cosmos only if 2–3 show the camera helps, and only with your OK to rent a GPU (roughly $2–4/hour for an 80 GB card).

Sources: [Cosmos Predict 2.5 LoRA fine-tuning (NVIDIA, Hugging Face)](https://huggingface.co/blog/nvidia/cosmos-fine-tuning-for-robot-video-generation),
[Cosmos Predict 2.5 prerequisites](https://docs.nvidia.com/cosmos/latest/prerequisites.html),
[TriCosmos-2.5 model card (48 GB inference note)](https://huggingface.co/SORA-Lab/TriCosmos-2.5-predict),
[ResWAM](https://arxiv.org/pdf/2611.19559), [World models to world action models tutorial](https://arxiv.org/pdf/2607.00836),
[V-JEPA Policy](https://arxiv.org/pdf/2609.37250), [world-model survey (V-JEPA 2-AC, DINO-WM, DreamGen)](https://huggingface.co/DiogenesLab/world-model-research/blob/67321076395415bda6791b1248facb5201c6ff47/world_models_survey.md).
