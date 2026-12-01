# Refinement pilot results

30 test scenes, C4 + scaffold model trained on 1,600 scenes. Both arms start from the same best-of-8 samples.
The refined arm rewrites the program with verifier feedback (executable → geometry → motion → force, see
`agentic/loop.py`); the control draws the same number of fresh samples per scene without feedback and keeps the one
that best fits the 16 observed frames. Neither arm sees the held-out frames 211–300 used for the IoU below.
Mean with 95% bootstrap CI.

| metric | start (best of 8) | **refined (feedback)** | resampling, equal budget |
|---|---|---|---|
| program runs ↑ | 0.533 [0.34, 0.72] | 0.533 [0.34, 0.72] | 0.667 [0.48, 0.83] |
| IoU (held-out) ↑ | 0.145 [0.07, 0.22] | 0.162 [0.09, 0.24] | 0.231 [0.14, 0.32] |
| geometry MAE ↓ | 0.107 [0.09, 0.13] | 0.109 [0.09, 0.13] | 0.106 [0.09, 0.13] |
| velocity rel. error ↓ | 0.528 [0.35, 0.72] | 0.506 [0.32, 0.71] | 0.632 [0.49, 0.78] |
| gravity log error ↓ | 0.247 [0.07, 0.43] | 0.247 [0.07, 0.43] | 0.230 [0.07, 0.40] |

Budget: 12–40 generations per scene, 772 in total, matched per scene in the control.

| file | content |
|---|---|
| `start_best_of_8/`, `refined/`, `resample_equal_budget/` | `summary.json` (all metrics) and `scores.jsonl` (per scene) |
| `trace.jsonl` | per scene and round: candidate errors, stage losses, accepted or rejected |
