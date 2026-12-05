# The latent life of a magical forest

I couldn't finish this painting. My kids could. Now it has a fox, a bat, a butterfly, a mini-beast, a snake
of uncertain intentions and about a hundred and thirty pompoms.

Then a 5-billion-parameter transformer on a gaming GPU made it move,
and I watched how.

![the forest and its path through latent space](docs/gif/latent-path.gif)

**Each curve is the clip as the model guesses it at one of its 40 steps — measured where the fox and its friend are.**
Each point is one moment of the clip; the axes are its two main directions of change (PCA).
This model doesn't draw frame after frame: all five seconds are one block of noise, cleaned up 40 times.
The first guesses barely move. Then the fox's path unfolds.

$$\hat x_0 = x_t - \sigma v$$

$x_t$ is what the model sees at step $t$ (the clip, buried in noise), $\sigma$ how much noise is left,
$v$ the model's estimate of noise minus clip — so $\hat x_0$ is its guess of the finished clip.


## The fox in the middle

I went looking for a fox inside the model. In layers 7 to 15, the words find the animals. They do not pick out the fox. → [the-fox-in-the-middle.md](the-fox-in-the-middle.md)

![the animals of one painting, as a video model finds them](docs/steer/cover.jpg)

![where the model looks for the word animals, layer by layer](docs/steer/f2-film.gif)

## How to steer a painting

Make the bat flap with a direction inside the model, not with words. Then ask the model where the animals are. → [steer/](steer/README.md)

## Three foxes from one painting

Three copies of the same photo, changed so slightly you can't see it. Same model, same seed.

![three foxes](docs/gif/three-foxes.gif)

Drag the slider yourself: [moudrkat.github.io/latent-forest](https://moudrkat.github.io/latent-forest/)

<details><summary>What is in here</summary>

- `model/` — Wan 2.2 TI2V-5B (open weights) via diffusers; fp8 weight storage so it fits 16 GB
- `lens/` — the model's prediction of the finished video at every step, and when the motion settles
- `geometry/` — the curves, the fork between two runs
- `hand/` — the same forest animated without a model: pompoms that pulse in place, creatures as cut-out puppets. The model won on the fox. The hand won on the pompoms.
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
