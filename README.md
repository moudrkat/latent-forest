# The latent life of a magical forest

I couldn't finish this painting. My kids could. Now it has a fox, a bat, a butterfly, a mini-beast, a snake
of uncertain intentions and about a hundred and thirty pompoms.

Then a 5-billion-parameter transformer on a gaming GPU made it move,
and I watched how.

![the forest and its path through latent space](geometry/fan-final-frame.png)

**Each curve is the video the model predicts at one of its 40 steps.**
Early on it predicts, roughly, the average of every video still possible — and the
average of all the ways a fox could run is a fox that stays put. That's the
tangle in the middle. Step by step the average sharpens and the path unfolds.

Two runs whose inputs differ by an invisible resampling of the photo stay close
until step 8 and part by step 10, while the video is still 95 % noise.
They never come back together. Physicists have a name for a moment like this:
spontaneous symmetry breaking.

$$\hat x_0 = x_t - \sigma v \;\approx\; \mathbb{E}[\,\text{video} \mid x_t,\ \text{painting},\ \text{prompt}\,]$$

Every claim, its number and its small print: [CLAIMS.md](CLAIMS.md).

**Five foxes from one painting** — drag one slider through the 40 steps: [moudrkat.github.io/latent-forest](https://moudrkat.github.io/latent-forest/)

<details><summary>What is in here</summary>

- `model/` — Wan 2.2 TI2V-5B (open weights) via diffusers; fp8 weight storage so it fits 16 GB
- `lens/` — the model's prediction of the finished video at every step, and when the motion settles
- `geometry/` — the curves, the fork between two runs
- `hand/` — the same forest animated without a model: pompoms that pulse in place, creatures as cut-out puppets. The model won on the fox. The pompoms are mine.
- `steer/` — moving one creature with a direction in the residual stream instead of the prompt (in progress: the bat moves, and also dissolves)
- `painting/` — the photo, the crop, the creatures' masks

Runs on the GPU box from a work dir that holds `les-final.jpg`.
</details>

<details><summary>References</summary>

- Liu, Gong & Liu, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023 — [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
- Raya & Ambrogioni, *Spontaneous Symmetry Breaking in Generative Diffusion Models*, NeurIPS 2023 — [arXiv:2305.19693](https://arxiv.org/abs/2305.19693)
- Biroli, Bonnaire, de Bortoli & Mézard, *Dynamical Regimes of Diffusion Models*, Nature Communications 15, 9957 (2024) — [arXiv:2402.18491](https://arxiv.org/abs/2402.18491)
- Wan 2.2 — [model](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [code](https://github.com/Wan-Video/Wan2.2)
</details>
