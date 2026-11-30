# Decode the five futures at a few steps: can you SEE the fork?
import torch, numpy as np, cv2, json
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video
M = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32).to("cuda")
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda(); std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()
RUNS = ["ref", "via800", "shift1px", "noise1", "jpeg92"]; STEPS = [1, 8, 12, 20, 40]
rows = {s: [] for s in STEPS}
import os; os.makedirs("futures/mp4", exist_ok=True)
for r in RUNS:
    D = torch.load(f"futures/{r}@40.pt"); X = D["x0"]; final = X[-1]
    for s in STEPS:
        z = X[s - 1].unsqueeze(0).to("cuda", torch.float32).clone(); z[:, :, 0] = final[:, 0].to("cuda", torch.float32)
        with torch.no_grad(): v = vae.decode(z * std + mean, return_dict=False)[0][0]      # C T H W in [-1,1]
        v = ((v.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)  # T H W C (RGB)
        export_to_video([f for f in v], f"futures/mp4/{r}-s{s:02d}.mp4", fps=16)
        cell = v[-1][200:400, 110:530]                         # last frame, animals strip (640x480 frame)
        rows[s].append(cv2.resize(cell, (315, 150)))
    print("decoded", r, flush=True)
grid = np.concatenate([np.concatenate(rows[s], 1) for s in STEPS], 0)
cv2.imwrite("futures_grid.jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)); print("GRIDDONE", flush=True)
