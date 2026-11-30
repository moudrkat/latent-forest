# Lens A: what the model "believes" the finished video is, at every denoising step.
import sys, torch, numpy as np, cv2, time, json
from PIL import Image
from diffusers.utils import export_to_video
sys.argv = ["animate.py", "zvirata", "42"]
src = open("animate.py").read()
exec(src[:src.index("img = Image.open")])          # builds pipe, PROMPTS, NEG, name, seed
img = Image.open("les-final.jpg").convert("RGB").resize((1280, 960), Image.LANCZOS).resize((1024, 768), Image.LANCZOS)  # exactly as animate.py

X0, SIG = [], []
sch = pipe.scheduler
orig = sch.convert_model_output
def hooked(model_output, *a, sample=None, **kw):
    x0 = orig(model_output, *a, sample=sample, **kw)
    X0.append(x0.detach().to("cpu", torch.bfloat16)); SIG.append(float(sch.sigmas[sch.step_index]))
    return x0
sch.convert_model_output = hooked

t0 = time.time()
lat = pipe(image=img, prompt=PROMPTS[name], negative_prompt=NEG, height=768, width=1024, num_frames=121,
           guidance_scale=5.0, num_inference_steps=40, output_type="latent",
           generator=torch.Generator("cuda").manual_seed(seed)).frames
print("gen", round(time.time() - t0), "s, steps captured", len(X0), flush=True)
final = lat.detach().to("cpu", torch.float32)
torch.save({"x0": X0, "sigma": SIG, "final": final.to(torch.bfloat16)}, "dream-x0.pt")
json.dump(SIG, open("dream-sigmas.json", "w"))

vae = pipe.vae; vae.to("cuda")
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda()
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()
def decode(z, path):
    z = z.to("cuda", torch.float32).clone(); z[:, :, 0] = final[:, :, 0].cuda()   # first frame = the painting, as in the pipeline
    with torch.no_grad(): v = vae.decode(z * std + mean, return_dict=False)[0]
    v = pipe.video_processor.postprocess_video(v, output_type="np")[0]
    export_to_video(list(v), path, fps=24); return v
pipe.transformer.to("cpu"); pipe.text_encoder.to("cpu"); torch.cuda.empty_cache()
t0 = time.time()
fin = decode(final, "dream-final.mp4"); print("vae decode", round(time.time() - t0), "s", flush=True)
STEPS = [1, 2, 4, 6, 8, 12, 20]
rows = []
for s in STEPS:
    v = decode(X0[s - 1], f"dream-step{s:02d}.mp4")
    rows.append(np.concatenate([cv2.resize(v[i], (256, 192)) for i in (0, 30, 60, 90, 120)], 1))
    print("step", s, "sigma", round(SIG[s - 1], 3), flush=True)
grid = (np.concatenate(rows, 0) * 255).clip(0, 255).astype(np.uint8)
cv2.imwrite("dream-grid.jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
print("DREAMDONE", flush=True)
