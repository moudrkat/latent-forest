# Decode the five futures at the slider's steps and cut each into a small sprite strip for the page.
import os, time, subprocess, torch, numpy as np, cv2
from diffusers import AutoencoderKLWan
M = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32).to("cuda")
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda(); std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()
RUNS = ["ref", "via800", "shift1px", "noise1", "jpeg92"]
STEPS = [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32, 36, 40]
FR = list(range(4, 49, 4))                       # 12 frames per loop (frame 0 is the painting, not predicted)
CW, CH = 344, 304; Y0, Y1, X0, X1 = 40, 420, 160, 590    # whole fox + brown animal, 640x480 frame
os.makedirs("page/sprites2", exist_ok=True)
for r in RUNS:
    X = torch.load(f"futures/{r}@40.pt")["x0"]; final = X[-1]
    for s in STEPS:
        out = f"page/sprites2/{r}-{s:02d}.jpg"
        if os.path.exists(out): continue
        t0 = time.time()
        z = X[s - 1].unsqueeze(0).to("cuda", torch.float32).clone(); z[:, :, 0] = final[:, 0].to("cuda", torch.float32)
        with torch.no_grad(): v = vae.decode(z * std + mean, return_dict=False)[0][0]
        v = ((v.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)
        strip = np.concatenate([cv2.resize(v[i][Y0:Y1, X0:X1], (CW, CH), interpolation=cv2.INTER_AREA) for i in FR], 1)
        cv2.imwrite(out, cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(r, s, round(time.time() - t0, 1), "s", flush=True)
print("PAGEDONE", flush=True)
