# pixels2physics

Pixels2Physics: Vision-to-MPM program synthesis via VLM fine-tuning and simulation-guided iterative refinement.

Project for CS 5787 Deep Learning (Fall 2026), Cornell Tech \
Ruowen Lou, Waikin Un, Chenghao Guan

---

Given the first 70% of a video of a 2D MPM simulation, a vision-language model infers the scene's physics (object
geometry, initial velocity, gravity) and writes a complete Taichi MPM program that reproduces the video. The program
is then run and its rollout compared with the held-out last 30% of the video, which the model never sees.

We study four questions:
1. **Fine-tuning.** Can LoRA SFT of a small VLM (Qwen3-VL-4B) learn to infer physics from video and to write runnable
   simulation programs?
2. **Refinement.** Can the same model improve its own program when it gets simulation feedback (error messages,
   comparison images), in a staged generator-verifier loop after SEIG / "Thinking in Blender"?
3. **Frame rate.** Given the whole video and the full scene configuration, how does the input frame rate (30 / 10 /
   2 FPS) affect physics inference and program writing? (`framerate/`)
4. **Reinforcement learning.** Does training on simulator reward (ReST-EM, DPO) improve the fine-tuned model?
   (`rl/`)

## Repository layout

| path | role |
|---|---|
| `scripts/build_sft_data.py` | builds ms-swift SFT datasets from the MPMWorlds scenes: frames, prompts per config, targets, ground-truth meta |
| `scripts/train_sft.py` | LoRA SFT with ms-swift, with a physics-weighted cross-entropy loss |
| `scripts/evaluate.py` | generation (vLLM), reference predictions (oracle, blind guess), scoring on both tracks, comparison tables |
| `scripts/run_pod.sh` | GPU part on a cloud VM: data → train → generate → upload → stop the VM |
| `scripts/score_all.sh` | CPU part: run every predicted program, score, write tables |
| `scripts/make_full_records.py` | records for the full-data run (every MPMWorlds scene; same validation and test scenes as SFT-2000) |
| `results/` | SFT results: per-config summaries and per-scene scores ([README](results/sft/README.md)), figures |
| `api_agentic/` | pure Qwen3-VL-Plus API parameter refinement with a fixed MPM solver, separate from SFT-based program refinement |
| `agentic/loop.py` | staged agentic refinement and the equal-budget resampling control |
| `agentic/feedback.py` | stage definitions, comparison images and text feedback, stage losses |
| `agentic/runner.py` | sandboxed Taichi rollout of a program (frame limit, traceback, static hints) |
| `agentic/run_pilot.sh` | the 30-scene refinement pilot on the GPU VM |
| `agentic/results/` | refinement pilot results and per-round traces ([README](agentic/results/README.md)) |
| `completed_agent/` | closed-loop variant with a fixed MPM solver: the model proposes a scene configuration instead of a program (Colab, [README](completed_agent/README.md)) |
| `agent_results/` | an example run of `completed_agent/` on one scene: proposals, verifier reports, comparison images, rollout |
| `framerate/` | frame-rate ablation (30 / 10 / 2 FPS) and the Full2FPS model: data, training, generation, scoring, results ([README](framerate/README.md)) |
| `rl/` | ReST-EM and DPO from simulation reward on top of Full2FPS, with results ([README](rl/README.md)) |
| `notebooks/` | dataset analysis and leakage audit (family-level overlap between scenes) |

## Data

We use 2000 scenes from the MPMWorlds dataset, each with a 300-frame video and the Taichi program that produced
it. Scenes come in families (a base scene and its variants), so we split by family: 1600 / 200 / 200 scenes for
train / validation / test. The full-data run keeps the same validation and test scenes and trains on every other
MPMWorlds family (9,942 scenes in total).

Each training record pairs 16 frames (384 px) from the first 70% of the video (frames 1–210) with a prompt, and the
target is a `<physics>` JSON block followed by a complete Taichi program. Configs differ only in what the prompt gives:

| config | given in the prompt | the model infers |
|---|---|---|
| `c1_full_aux` | material, geometry, motion | (writes the program only) |
| `c2_no_position` | material, motion | geometry |
| `c4_no_state` | material | geometry, initial velocity, gravity |
| `c4_scaffold` | material + program scaffold (imports, field declarations, function signatures) | same as C4 |

## Method

**SFT** (`scripts/train_sft.py`). LoRA fine-tuning of Qwen3-VL-4B with [ms-swift](https://github.com/modelscope/ms-swift),
using a weighted cross-entropy that upweights the `<physics>` block and the physical values in the code.

**Frame-rate ablation** (`framerate/`). The model gets the whole 10 s video at 30, 10 or 2 FPS plus the complete
scene configuration and writes the original `program.py`. An equal-step pilot compares the three rates; the full run
(Full2FPS) trains 2 FPS with the program scaffold for 2 epochs.

**Reinforcement learning** (`rl/`). Starting from Full2FPS, one round of ReST-EM (keep high-reward samples, SFT on
them) and DPO on simulator-ranked pairs. Reward: 0 (no code), 0.1 (no video), or 0.3 + 0.35 · IoU + 0.35 · (1 − W-MAE).

**Agentic refinement** (`agentic/loop.py`). Starting from the best of 8 samples, the SFT model rewrites its own
program from simulation feedback in stages (executable → geometry → motion → force); a verifier keeps a rewrite only
if it fits the observed frames better. Control: equal-budget resampling without feedback.

**Pure API agentic iteration** (`api_agentic/`). An off-the-shelf Qwen3-VL-Plus API model iteratively proposes scene-parameter updates inside a fixed Taichi MPM solver across scene, motion, contact, and dynamics stages. This baseline uses neither SFT weights nor SFT-generated programs; unlike `agentic/loop.py`, it does not rewrite the solver kernel.

**Closed-loop scene fitting** (`completed_agent/`). Instead of writing a program, Qwen3-VL proposes a scene
configuration; a fixed Taichi MPM solver executes it, and a verifier compares the resulting frames with the
observations. The agent uses the feedback to request another proposal and keeps the best executable candidate.
An example run is in `agent_results/`.


## Evaluation

| track | metric | meaning |
|---|---|---|
| physics | geometry MAE, motion relative error, gravity log error | inferred values vs ground truth |
| physics | fill IoU (held-out) | inferred values substituted into the ground-truth program, then run |
| code | sim success | the model's own program runs and renders the video |
| code | IoU (held-out) | occupancy IoU between rollout and video on frames 211–300 |
| code | W-MAE (held-out), OCS | motion-activity error, object collapse |

References: **blind guess** (train-set mode, lower bound) and **oracle** (ground-truth program, upper bound).

## Results

**SFT** (200 test scenes; full table with 95% CIs in [results/sft/README.md](results/sft/README.md)):

| model | geometry MAE ↓ | velocity rel. err ↓ | gravity log err ↓ | fill IoU ↑ | program runs ↑ | IoU (held-out) ↑ |
|---|---|---|---|---|---|---|
| blind guess | 0.173 | 0.519 | 0.258 | 0.037 | 0.000 | 0.000 |
| C1 (all physics given) | given | given | given | – | 0.270 | 0.108 |
| C4 | 0.075 | 0.608 | 0.384 | 0.632 | 0.210 | 0.038 |
| C4 + scaffold | 0.099 | 0.612 | 0.348 | 0.583 | 0.280 | 0.056 |
| **C4 + scaffold, full data** | **0.060** | **0.416** | 0.341 | **0.697** | **0.715** | **0.330** |
| oracle | 0 | 0 | 0 | 0.749 | 0.955 | 0.866 |

- Geometry is learned from video with both datasets; velocity beats the blind guess only with full data; gravity
  never does.
- With 1,600 scenes, writing the program is the bottleneck: the inferred values give IoU 0.58 in the ground-truth
  program, but the model's own program runs only 28% of the time. Even C1, with every physical value given, runs
  27% of the time. Training on all 9,942 scenes raises it to 72% and held-out IoU from 0.056 to 0.330.

**Refinement** (30-scene pilot from best-of-8; [agentic/results/README.md](agentic/results/README.md)): held-out IoU
0.145 → **0.162** with feedback, but **0.231** with equal-budget resampling. A 4B SFT model does not use simulation
feedback better than drawing more samples.

![Case study, scene 398](results/figures/fig_case_study_398.png)

*Scene 398: all eight SFT samples crash; refinement makes a program run but builds the wrong scene; same-budget
resampling and the full-data model recover the layout. Red frames are held out.*

**Pure API agentic iteration** (6 scenes): all six final configurations produced 300-frame rollouts; mean occupancy IoU was **0.4985** on the observed prefix and **0.4949** on the held-out suffix. This small experiment is not directly comparable to the 200-scene SFT results, and three scenes were inspected in earlier pilots.

Frame-rate and RL results: [framerate/README.md](framerate/README.md), [rl/README.md](rl/README.md).

## How to run

Requirements: ms-swift, vLLM, taichi 1.7.4, ffmpeg.

```bash
# 1. build the SFT data
python scripts/build_sft_data.py --data-root data/SFT-2000 --out data/sft_v1

# 2. train and generate
bash scripts/run_pod.sh c4_no_state

# 3. run the programs and score
PYTHON=.venv-eval/bin/python bash scripts/score_all.sh

# 3b. full-data run: records for every scene (same val/test), then the c4_scaffold data; train and score as above
python scripts/make_full_records.py --archive-root data/sft_full_raw --out data/sft_full_src
python scripts/build_sft_data.py --data-root data/sft_full_src --out data/sft_full --configs c4_scaffold --no-controls

# 4. agentic refinement, then score
bash agentic/run_pilot.sh
.venv-eval/bin/python scripts/evaluate.py score --pred runs/agentic/pilot/pred.jsonl --config c4_no_state --simulate

# 5. frame-rate ablation and Full2FPS (one A100 80GB), then RL on top of it (RunPod, one 96 GB GPU)
bash framerate/run_gpu.sh
bash rl/run_gpu.sh && bash rl/run_dpo.sh
```

Results of the frame-rate and RL tracks are in [framerate/README.md](framerate/README.md) and
[rl/README.md](rl/README.md).
