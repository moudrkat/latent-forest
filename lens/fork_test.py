# Is the fork a property of the model (same sigma across pairs and step counts) or of the sampler / one lucky pair?
import sys, io, json, time, torch, numpy as np
from PIL import Image, ImageFilter
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
M = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"; W, H, NF, SEED = 640, 480, 49, 42
STYLE = ("A naive acrylic painting on canvas, painted by children, comes alive. Keep the painted style, the thick brush "
         "strokes, the canvas texture and the glued pompoms and sequins exactly as they are. ")
PROMPT = STYLE + ("The painted animals in the enchanted forest come to life: the brown animal and the orange animal step "
   "forward through the grass and sniff each other playfully, the little animals on the ground wake up and stretch. "
   "Tiny glowing sparkles swirl around them like fairy dust, sequin butterflies flutter up into the air, "
   "the pompoms glow like little lanterns. Soft breeze moves the grass. Whimsical storybook magic, static camera.")
NEG = ("photorealistic, 3d render, realistic animals, new objects, text, watermark, blurry, distorted, deformed, "
       "static image, frozen, low quality, jpeg artifacts, ugly faces")
vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(M, vae=vae, torch_dtype=torch.bfloat16)
pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
src = Image.open("les-final.jpg").convert("RGB")
def ref(): return src.resize((W, H), Image.LANCZOS)
def jpeg(im):
    b = io.BytesIO(); im.save(b, "JPEG", quality=92); b.seek(0); return Image.open(b).convert("RGB")
rng = np.random.default_rng(0)
VARIANTS = {
    "ref": ref,
    "via800": lambda: src.resize((800, 600), Image.LANCZOS).resize((W, H), Image.LANCZOS),
    "shift1px": lambda: Image.fromarray(np.roll(np.asarray(ref()), 1, axis=1)),
    "noise1": lambda: Image.fromarray(np.clip(np.asarray(ref()).astype(int) + rng.integers(-1, 2, (H, W, 3)), 0, 255).astype(np.uint8)),
    "jpeg92": lambda: jpeg(ref()),
}
sch = pipe.scheduler; orig = sch.convert_model_output; CAP = {}
def hooked(mo, *a, sample=None, **kw):
    x0 = orig(mo, *a, sample=sample, **kw)
    CAP["x0"].append(x0[0].to("cpu", torch.bfloat16)); CAP["sig"].append(float(sch.sigmas[sch.step_index])); return x0
sch.convert_model_output = hooked
def run(name, steps):
    CAP["x0"], CAP["sig"] = [], []
    pipe(image=VARIANTS[name](), prompt=PROMPT, negative_prompt=NEG, height=H, width=W, num_frames=NF, guidance_scale=5.0,
         num_inference_steps=steps, output_type="latent", generator=torch.Generator("cuda").manual_seed(SEED))
    X = torch.stack(CAP["x0"]); torch.save({"x0": X, "sigma": CAP["sig"]}, f"futures/{name}@{steps}.pt")
    return X[:, :, 1:, 12:25, 11:33].float(), list(CAP["sig"])
def fork(a, b, sig):
    g = [(a[s] - b[s]).norm().item() / (a[-1] - b[-1]).norm().item() for s in range(len(a))]
    k = next(i for i, x in enumerate(g) if x >= 0.7)          # first step past the midpoint of the jump
    return dict(gap=[round(x, 3) for x in g], sigma=[round(x, 4) for x in sig], split_step=k + 1, split_sigma=round(sig[k], 4))
import os; os.makedirs('futures', exist_ok=True)
t0 = time.time(); out = {}
R = {}
for steps in (40, 30, 60):
    R[("ref", steps)] = run("ref", steps); print("ref", steps, round(time.time() - t0), "s", flush=True)
    for v in (["via800", "shift1px", "noise1", "jpeg92"] if steps == 40 else ["via800"]):
        x, sig = run(v, steps); f = fork(R[("ref", steps)][0], x, sig)
        out[f"{v}@{steps}"] = f
        print(f"{v:9s} steps={steps}  split at step {f['split_step']:2d}  sigma {f['split_sigma']:.3f}   ", round(time.time() - t0), "s", flush=True)
        json.dump(out, open("fork_test.json", "w"), indent=1)
print("FORKTESTDONE", flush=True)
