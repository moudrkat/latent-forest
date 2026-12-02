# Step 1 of steer5: VAE-encode the puppet videos alone (own process, so the GPU is clean for the transformer).
import torch, numpy as np, cv2
from diffusers import AutoencoderKLWan
vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder="vae", torch_dtype=torch.float32).to("cuda")
def load(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    v = torch.from_numpy(np.stack(fr[:49])).float().permute(3, 0, 1, 2)[None] / 127.5 - 1
    with torch.no_grad(): z = vae.encode(v.to("cuda")).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(z)
    return ((z - mean) / std).cpu()
torch.save({k: load(f"flap/{k}.mp4") for k in ("flap", "still")}, "flap/z.pt"); print("ENCODED")
