# Claims → evidence

Every sentence of the post, with what backs it.

**Convention** (verified in the sampler's code, diffusers `UniPCMultistepScheduler`, `use_flow_sigmas`):
`xₜ = (1−σ)·x₀ + σ·ε`, where `x₀` is the clean video latent and `ε` the noise; the network outputs `v ≈ ε − x₀`;
the sampler forms `x̂₀ = xₜ − σ·v` (`convert_model_output`, `flow_prediction` branch).
Liu et al. write the same with time reversed and the labels swapped (their `X₀` is the noise, `X₁` the data,
`Xₜ = tX₁ + (1−t)X₀`, velocity `X₁ − X₀`). Either way: if `v = E[ε − x₀ | xₜ]`, then
`xₜ − σ·v = E[(1−σ)x₀ + σε − σε + σx₀ | xₜ] = E[x₀ | xₜ]`. The expectation is also conditioned on the painting and the prompt.

| claim | evidence | caveat |
|---|---|---|
| The model is Wan 2.2 TI2V-5B, a ~5B diffusion transformer trained with flow matching, open weights | [model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B); its `scheduler_config.json`: `prediction_type: flow_prediction`, `use_flow_sigmas: true`, `flow_shift: 5.0`; [code](https://github.com/Wan-Video/Wan2.2) | — |
| Ran on one gaming GPU | RTX 4070 Ti SUPER 16 GB; transformer weights stored in fp8, computed in bf16; 1024×768, 121 frames, 40 steps, 555 s | fp8 storage is ours, not the default |
| This model makes all 5 seconds at once, refined 40 times | the pipeline denoises one latent tensor `48 × 31 × 48 × 64` (channels × latent frames × h × w, all frames) per step; shape read from the saved latents | not true of every video model — some are autoregressive |
| At every step the model predicts the finished video | `x̂₀ = xₜ − σ·v`, captured from the sampler at each step (`lens/dream.py`) | — |
| …and that prediction is (roughly) the average of all videos still possible | rectified flow: the least-squares loss is minimised by `v(x,t) = E[X₁ − X₀ | Xₜ = x]` ([Liu, Gong & Liu, ICLR 2023, eq. 1–2](https://arxiv.org/abs/2209.03003)); in our convention this gives `x̂₀ = E[x₀ | xₜ]` (see top) | **approximate twice**: the network only approximates the optimum, and we sampled with guidance 5, so the prediction is a pushed (extrapolated) version of that average |
| Early on the animals barely move (the tangle) | motion energy in the animals' region, step 1: 0.022 vs final 0.109 (`lens/results/commit.json`) | latent-space measure; region covers fox + brown animal |
| The motion settles gradually, not at once | correlation of frame-to-frame latent change with the final one, animals' region: 0.12 (step 1), 0.32 (8), 0.65 (20), 0.82 (30) | one run |
| Two runs differing only by image resampling stay close until step 8 and part by step 10 | distance between the two runs' predicted videos (animals' region), relative to their final distance: 0.30 (step 1), 0.42 (8), 0.55 (9), 0.86 (10), ~1.0 after (`geometry/fork.json`) | **one pair of runs**; same seed and prompt; inputs differ by resizing 1280×960→1024×768 vs direct; GPU nondeterminism adds a little too (the same input reproduced at PSNR 31–36 dB) |
| …while the video is still ~95 % noise | σ at step 10 = 0.945 (`lens/dream-sigmas.json`); 40 steps, `flow_shift` 5 | σ is the noise weight in `xₜ = (1−σ)x₀ + σε` |
| After that they never come back together | distance stays 0.89–1.02 for steps 12–40 | NOT "the future is decided": each run keeps refining its own motion up to step ~30 |
| This looks like spontaneous symmetry breaking | diffusion dynamics leave a central fixed point that loses stability ([Raya & Ambrogioni, NeurIPS 2023](https://arxiv.org/abs/2305.19693)); "speciation time", compared to symmetry breaking at a phase transition, Landau-type expansion ([Biroli, Bonnaire, de Bortoli & Mézard, Nat. Commun. 15, 9957 (2024)](https://arxiv.org/abs/2402.18491)) | our pair is *consistent with* this, not a test of it |
| Each curve is the video the model predicts at one step (animals' region) | PCA of the animals' latent region (latent frames 1–30; frame 0 is the encoded painting), plane of the final video (47 % + 26 % of its variance); curves lightly smoothed (1-2-1, Catmull-Rom) | the two runs' split is not visible in this 2-D plane; the bottom line shows it |

Not claimed: that the uncertainty spreads like a wave packet. We looked (`lens/spread.py`, `lens/results/spread.json`) and found no √t spreading.
