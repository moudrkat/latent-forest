# Region steering: make ONE creature move with a direction in the residual stream, not with the prompt.
import sys, time, json, torch, numpy as np, cv2
from PIL import Image
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video
torch.manual_seed(0)
M = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
W, H, NF, STEPS, SEED = 640, 480, 49, 30, 42
GW, GH, GF = W // 32, H // 32, (NF - 1) // 4 + 1           # token grid 20 x 15 x 13
LAYERS = [15]
STEER_STEPS = range(4, 16)                                  # ~ where the lens saw the motion being decided (8-16 of 40)
STYLE = ("A naive acrylic painting on canvas, painted by children. Keep the painted style, the thick brush strokes, "
         "the canvas texture and the glued pompoms and sequins exactly as they are. Static camera. ")
P_MOVE = STYLE + "The painted animals come alive: they walk, turn their heads, flap their wings and move around."
P_STILL = STYLE + "The painted animals stand perfectly still, frozen, not moving at all. Nothing moves."
P_NEUTRAL = STYLE + "An enchanted forest."
P_BAT_MOVE = STYLE + "The brown bat high on the tree at the top right flaps its wings up and down."
P_BAT_STILL = STYLE + "The brown bat high on the tree at the top right hangs perfectly still, wings folded, not moving."
NEG = "photorealistic, 3d render, realistic animals, new objects, text, watermark, blurry, distorted, deformed, low quality"

vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(M, vae=vae, torch_dtype=torch.bfloat16)
pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
img = Image.open("les-final.jpg").convert("RGB").resize((W, H), Image.LANCZOS)

def tokmask(names):
    m = sum(cv2.imread(f"masks/mask2-{n}.png", 0).astype(np.float32) / 255 for n in names)
    g = cv2.resize(np.clip(m, 0, 1), (GW, GH), interpolation=cv2.INTER_AREA) > 0.25
    full = np.zeros((GF, GH, GW), bool); full[1:] = g            # every latent frame except the given first one
    return torch.from_numpy(full.reshape(-1))
ANIM = tokmask(["oranzove", "hnede"]); BAT = tokmask(["nahore"])
print("tokens: animals", int(ANIM.sum()), "bat", int(BAT.sum()), "of", GF * GH * GW, flush=True)

st = dict(cap=None, win=STEER_STEPS, call=0, mode=None, acc={L: [] for L in LAYERS}, v=None, L=None, dose=0.0, mask=None)
def pre(mod, a, kw): st["call"] += 1
pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
def mk(L):
    def hook(mod, inp, out):
        step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
        if step not in st["win"]: return
        if st["mode"] == "capture" and cond:
            st["acc"][L].append(out[0, st["cap"].to(out.device)].float().mean(0).cpu())
        if st["mode"] == "steer" and L == st["L"] and st["dose"] != 0:
            out = out.clone(); m = st["mask"].to(out.device)
            out[:, m] += (st["dose"] * st["v"]).to(out.device, out.dtype)
            return out
    return hook
for L in LAYERS: pipe.transformer.blocks[L].register_forward_hook(mk(L))

def run(prompt, path):
    st["call"] = 0
    v = pipe(image=img, prompt=prompt, negative_prompt=NEG, height=H, width=W, num_frames=NF, guidance_scale=5.0,
             num_inference_steps=STEPS, generator=torch.Generator("cuda").manual_seed(SEED)).frames[0]
    export_to_video(v, path, fps=16); return np.asarray(v)

def motion(v, names):           # mean abs frame-to-frame change inside the region (pixels, 0..1)
    m = sum(cv2.imread(f"masks/mask2-{n}.png", 0) for n in names)
    m = cv2.dilate(cv2.resize(m, (W, H)), np.ones((15, 15), np.uint8)) > 0
    d = np.abs(np.diff(v.astype(np.float32), axis=0)).mean(-1)
    return float(d[:, m].mean())
def drift(v, names):            # how far the region at the end is from the painting (first frame)
    m = cv2.resize(sum(cv2.imread(f"masks/mask2-{n}.png", 0) for n in names), (W, H)) > 0
    return float(np.abs(v[-1].astype(np.float32) - v[0].astype(np.float32)).mean(-1)[m].mean())


def strip(v, path):                 # bat crop, frames 0,12,24,36,48
    m = cv2.resize(cv2.imread("masks/mask2-nahore.png", 0), (W, H)) > 0
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(ys.min() - 20, 0), min(ys.max() + 20, H), max(xs.min() - 30, 0), min(xs.max() + 30, W)
    cv2.imwrite(path, cv2.cvtColor(np.concatenate([v[i][y0:y1, x0:x1] for i in (0, 12, 24, 36, 48)], 1), cv2.COLOR_RGB2BGR))
t0 = time.time(); res = []
def log(tag, v, **kw):
    r = dict(tag=tag, bat_motion=round(motion(v, ["nahore"]), 4), animals_motion=round(motion(v, ["oranzove", "hnede"]), 4),
             bat_drift=round(drift(v, ["nahore"]), 4), **kw)
    res.append(r); print(json.dumps(r), round(time.time() - t0), "s", flush=True); json.dump(res, open("steer2-results.json", "w"), indent=1)
    strip(v, f"strip-{tag}.jpg")
# capture the bat-specific direction (and check the prompt itself moves the bat)
st["mode"] = "capture"; st["cap"] = BAT; st["win"] = STEER_STEPS
st["acc"] = {15: []}; v = run(P_BAT_MOVE, "bat-prompt-move.mp4"); mv = torch.stack(st["acc"][15]).mean(0); log("prompt-move", v)
st["acc"] = {15: []}; v = run(P_BAT_STILL, "bat-prompt-still.mp4"); sv = torch.stack(st["acc"][15]).mean(0); log("prompt-still", v)
vb = mv - sv
mu = (mv + sv) / 2; vb_ortho = vb - (vb @ mu) / (mu @ mu) * mu         # remove the "what is there" component
print("bat dir |v|", round(float(vb.norm()), 2), " |v_ortho|", round(float(vb_ortho.norm()), 2), " cos(v, mean act)", round(float(vb @ mu / vb.norm() / mu.norm()), 3), flush=True)
old = torch.load("dirs.pt")[15]
print("cos(bat dir, old animals dir)", round(float(vb @ old / vb.norm() / old.norm()), 3), flush=True)
torch.save({"bat": vb, "bat_ortho": vb_ortho}, "dirs-bat.pt")
st["mode"] = "steer"; st["mask"] = BAT; st["L"] = 15
st["win"] = STEER_STEPS; st["dose"] = 0.0; st["v"] = vb; log("base", run(P_NEUTRAL, "bat2-base.mp4"))
for name, vec, win, doses in [("bat", vb, STEER_STEPS, (2.0, 4.0, 8.0)), ("ortho", vb_ortho, STEER_STEPS, (4.0, 8.0)), ("bat-early", vb, range(4, 10), (4.0, 8.0))]:
    for d in doses:
        if time.time() - t0 > 25 * 60: print("time budget hit", flush=True); break
        st["v"], st["dose"], st["win"] = vec, d, win
        log(f"{name}-d{d:g}", run(P_NEUTRAL, f"bat2-{name}-d{d:g}.mp4"), dose=d)
print("STEER2DONE", flush=True)
