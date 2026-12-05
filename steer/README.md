# How to steer a painting

Seven animals, one painting, one video model ([Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)).
The goal: make the bat flap.

### 1. Ask nicely

![still vs flap prompt](../docs/steer/1-prompt.gif)

Left: *"the bat hangs perfectly still"*. Right: *"the bat flaps its wings up and down"*.
Same bat, both times. (Motion ≈ 0.006 in both.)

### 2. Show it instead

![puppet](../docs/steer/2-puppet.gif)

A puppet: wings rotated by hand in OpenCV. No model.

### 3. Take the difference

Feed the model the puppet video, and the still painting, with the same noise. Inside it, subtract:

**v = h(puppet) − h(still)**

where h are the activations after block 15, on the bat's tokens, at denoising steps 4–15 of 30, averaged over 3 noises.

### 4. Push

![random vs puppet push](../docs/steer/3-steer.gif)

The prompt for both: *"An enchanted forest."* Left: a random direction. Right: v. Same size, added only on the bat.

| | bat motion |
|---|---|
| no push | 0.003 |
| random push | 0.003 |
| **v** | **0.053** |

### 5. It doesn't say "flap"

![own vs bat direction on the butterfly](../docs/steer/4-swap.gif)

The butterfly. Left: pushed by its own puppet's direction. Right: by the **bat's**. Pompoms, both times.

Seven puppets, seven ways of moving, and their directions point almost the same way (cosine 0.75–0.89).
v says *come alive*. The painting decides into what.

### 6. Where are the animals?

So far I aimed the push with masks I drew by hand. Does the model know where the animals are?

![probe](../docs/steer/5-probe.jpg)

A linear probe on the same activations, taught on three animals only (fox, bat, snake). Right: where it thinks the animals are.
It finds the butterfly, the brown one and the red one, which it never saw.

| finding an animal it never saw (AUC) | the model's input | block 15 |
|---|---|---|
| snake (taught on the other six) | 0.80 | 0.98 |
| bat (taught on the other six) | 0.81 | 0.93 |
| butterfly (taught on the other six) | 0.86 | 1.00 |
| 4 unseen, taught on 3 | 0.86 | 0.96 |

Fox and the red one are easy anywhere, they are the only orange and red. The rest the model separates from the paint.

### 7. Let the model aim

![whole painting vs aimed by the probe](../docs/steer/6-aimed.gif)

Left: *come alive* on the whole painting. The whole painting comes alive, into fog.
(Same at blocks 5 and 25: there is no single *animal, come alive* direction. Pushed everywhere, the forest moves as much as the animals.)
Right: the same push, but on each token scaled by the probe: about half for the animals it never saw (butterfly 0.56, brown one 0.52, red one 0.88), at most 0.04 for any bit of forest or pompom.

| | 3 taught | 4 unseen | forest |
|---|---|---|---|
| no push | 0.003 | 0.005 | 0.005 |
| whole painting | 0.044 | 0.054 | 0.052 |
| **aimed by the probe** | **0.047** | **0.048** | **0.005** |

The animals wake up, also the ones the probe never saw. The forest is left out, and stays still.

### What it can't do

- Flap. The puppet's rhythm does not come through, not even when the push itself alternates up, down, up.
- The blue one: the probe barely lights it (0.18), so it barely moves (0.010).
- Push harder (32) and animals turn into pompoms, red membranes or fog.
- One seed, 640×480, 49 frames.

<details><summary>Numbers</summary>

Motion = mean absolute change between neighbouring frames, pixels in 0–1, inside the region (animal masks dilated by 15 px; "forest" = more than one token away from any animal), frames 12–48.
Push = norm of what is added per token (20 in step 7, 32 in steps 4–5). Directions are unit length; in step 4 per token.
Probe: logistic regression on standardised activations, averaged over steps 4–15 and 3 noises; animal = token at least 40 % inside a mask, forest = under 2 % (pompoms and sequins count as forest). AUC: unseen animal's tokens vs forest tokens. Input = the VAE latent, the 2×2 patch each token is made of.
Code: `steer/flap/`, `steer/zoo/`.
</details>
