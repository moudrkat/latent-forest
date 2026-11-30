# The latent life of a magical forest

A painting I could not finish, finished by my kids, animated on a home GPU
(RTX 4070 Ti SUPER, 16 GB) with an open-weight video model — and then looked into.

![what the model predicts as the finished video, step by step](lens/results/sen-zviratek.png)

*Rows: denoising step 1, 2, 4, 8, 12, 20, final. Columns: video time 0–5 s.*

<details><summary>What is here</summary>

- `painting/` — the photo, the straightened crop, masks of the creatures
- `model/animate.py` — Wan 2.2 TI2V-5B (diffusers), fp8 weight storage to fit 16 GB
- `hand/` — the same forest animated without a model: pompoms pulse in place, creatures as cut-out puppets; `compose.py` puts the puppets into the model's video
- `lens/` — the model's predicted clean video (x̂₀ = x_t − σ·v) at every step; `commit.py` measures when the motion is decided
- `steer/` — steering directions in the transformer's residual stream (in progress)

Everything runs on the GPU box from a work dir that holds `les-final.jpg`.
</details>

<details><summary>Measured so far</summary>

| step | σ | motion vs final (animals) | two near-identical inputs agree |
|---|---|---|---|
| 1 | 1.00 | 0.12 | 0.84 |
| 8 | 0.96 | 0.32 | 0.79 |
| 12 | 0.93 | 0.45 | 0.65 |
| 20 | 0.85 | 0.65 | 0.62 |
| 30 | 0.66 | 0.82 | 0.62 |

Correlation of frame-to-frame latent change, animal region. One pair of runs.
The motion is not decided in the first steps; it settles gradually up to ~step 30.
Two inputs differing only in image resampling part ways between steps 8 and 16.
The "uncertainty spreads like a wave packet" idea did not hold (`lens/results/spread.json`).
</details>
