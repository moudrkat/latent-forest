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
| NOT CLAIMED in the post: "that prediction is the average of all videos still possible" | rectified flow: the least-squares loss is minimised by `v(x,t) = E[X₁ − X₀ | Xₜ = x]` ([Liu, Gong & Liu, ICLR 2023, eq. 1–2](https://arxiv.org/abs/2209.03003)); in our convention this gives `x̂₀ = E[x₀ | xₜ]` (see top) | holds only **without guidance**. We sampled with guidance 5: x̂₀ = 5·x̂₀(prompt) − 4·x̂₀(negative prompt), which is not the conditional expectation of any distribution |
| Early on the animals barely move (the tangle) | motion energy in the animals' region, step 1: 0.022 vs final 0.109 (`lens/results/commit.json`) | latent-space measure; region covers fox + brown animal |
| The motion settles gradually, not at once | correlation of frame-to-frame latent change with the final one, animals' region: 0.12 (step 1), 0.32 (8), 0.65 (20), 0.82 (30) | one run |
| (page only) Runs from invisibly different copies of the photo part early | distance between the two runs' predicted videos (animals' region), relative to their final distance: 0.30 (step 1), 0.42 (8), 0.55 (9), 0.86 (10), ~1.0 after (`geometry/fork.json`). Repeat at 640×480 (`lens/results/fork_test.json`): four more pairs part at steps 8, 8, 12, 9 (σ 0.959, 0.959, 0.930, 0.952); one pair with 30/40/60 steps parts at steps 10/8/16 (σ 0.921/0.959/0.938) | **one pair of runs**; same seed and prompt; inputs differ by resizing 1280×960→1024×768 vs direct; GPU nondeterminism adds a little too (the same input reproduced at PSNR 31–36 dB) |
| (page only) …while the noise weight σ is still 0.92–0.96 | σ at step 10 = 0.945 (`lens/dream-sigmas.json`); 40 steps, `flow_shift` 5 | σ is an amplitude weight; by energy the latent is >99 % noise there. The step index is NOT stable across step counts |
| (not claimed) "they never come back together" | distance stays 0.89–1.02 for steps 12–40 | the gap is normalised by the final gap, so it ends at 1 by construction; no identical-input control was run |
| NOT CLAIMED: spontaneous symmetry breaking | diffusion dynamics leave a central fixed point that loses stability ([Raya & Ambrogioni, NeurIPS 2023](https://arxiv.org/abs/2305.19693)); "speciation time", compared to symmetry breaking at a phase transition, Landau-type expansion ([Biroli, Bonnaire, de Bortoli & Mézard, Nat. Commun. 15, 9957 (2024)](https://arxiv.org/abs/2402.18491)) | our protocol differs (fixed noise, perturbed conditioning, guidance 5); a real test would clone xₜ at step k with fresh noise |
| Each curve is the video the model predicts at one step (animals' region) | PCA of the animals' latent region (latent frames 1–30; frame 0 is the encoded painting), plane of the final video (47 % + 26 % of its variance); curves lightly smoothed (1-2-1, Catmull-Rom) | the plane is fitted to the final clip, so early curves look small partly by construction; motion energy (0.022 vs 0.109) is measured outside the PCA |

Not claimed: that the uncertainty spreads like a wave packet. We looked (`lens/spread.py`, `lens/results/spread.json`) and found no √t spreading.
