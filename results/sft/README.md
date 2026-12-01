# SFT results

Test split: 200 scenes (held-out families). Mean with 95% bootstrap CI. Physics errors are on the inferred values;
fill IoU puts the inferred values into the ground-truth program; *program runs* and *IoU (held-out)* use the
model's own program, scored on frames 211–300, which the model never sees. A program that crashes scores IoU 0.

All models are Qwen3-VL-4B + LoRA trained on the 1,600-scene split, except *full data* (9,942 scenes, same test split).

| metric | C1 (all physics given) | C2 (positions hidden) | C4 (materials only) | C4 + scaffold | C4 + scaffold, best of 8 | **C4 + scaffold, full data** | blind guess | oracle |
|---|---|---|---|---|---|---|---|---|
| geometry MAE ↓ | given | 0.108 [0.08, 0.14] | 0.075 [0.06, 0.09] | 0.099 [0.08, 0.12] | 0.105 [0.09, 0.12] | 0.060 [0.04, 0.08] | 0.173 [0.14, 0.20] | 0.000 [0.00, 0.00] |
| velocity rel. error ↓ | given | given | 0.608 [0.41, 0.77] | 0.612 [0.45, 0.78] | 0.651 [0.50, 0.80] | 0.416 [0.22, 0.62] | 0.519 [0.27, 0.80] | 0.000 [0.00, 0.00] |
| gravity log error ↓ | given | given | 0.384 [0.18, 0.58] | 0.348 [0.14, 0.55] | 0.395 [0.20, 0.57] | 0.341 [0.06, 0.67] | 0.258 [0.10, 0.45] | 0.000 [0.00, 0.00] |
| fill IoU (held-out) ↑ | – | 0.518 [0.08, 0.77] | 0.632 [0.37, 0.76] | 0.583 [0.31, 0.74] | – | 0.697 [0.41, 0.84] | 0.037 [0.01, 0.09] | 0.749 [0.45, 0.92] |
| program runs ↑ | 0.270 [0.14, 0.39] | 0.195 [0.11, 0.31] | 0.210 [0.13, 0.29] | 0.280 [0.19, 0.38] | 0.560 [0.40, 0.71] | 0.715 [0.60, 0.82] | 0.000 [0.00, 0.00] | 0.955 [0.87, 1.00] |
| IoU (held-out) ↑ | 0.108 [0.05, 0.17] | 0.042 [0.02, 0.07] | 0.038 [0.02, 0.06] | 0.056 [0.03, 0.09] | 0.106 [0.06, 0.15] | 0.330 [0.21, 0.44] | 0.000 [0.00, 0.00] | 0.866 [0.78, 0.92] |

*given*: the value is in the prompt. `–`: the metric does not apply.

Each folder holds `summary.json` (all metrics, per-variant breakdown) and `scores.jsonl` (one line per test scene).
`table_1600.md` is the full table for the 1,600-scene runs, including the controls (blank and shuffled frames,
best-of-4, last checkpoint).
