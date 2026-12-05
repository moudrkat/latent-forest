# Ask the model where the animals are, with no examples at all: the prompt contains the word "animals";
# read how much each image token attends to that word in the cross-attention of every block (steps 4-15, 3 noises).
# Then push "come alive" on the whole painting, scaled per token by that map (prompt for the push: neutral, no "animals").
import time, json, gc, torch, numpy as np, cv2
from diffusers.models.transformers import transformer_wan as tw
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer13-results.json"))
P_ANIM = STYLE + "The painted animals in an enchanted forest."
ids = pipe.tokenizer(P_ANIM, return_tensors="pt").input_ids[0].tolist()
AT = [i for i, t in enumerate(ids) if "animal" in pipe.tokenizer.decode([t]).lower()]
print("animal token idx", AT, [pipe.tokenizer.decode([ids[i]]) for i in AT], flush=True)
Z = torch.load("zoo/z.pt")["still"]
class Stop(Exception): pass
cap = dict(z=None, eps=None)
def pre_swap(mod, args, kw):
    step = (st["call"] - 1) // 2
    if cap["z"] is None or step not in STEER_STEPS: return
    hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
    s = float(pipe.scheduler.sigmas[step]); new = hs.clone()
    new[:, :, 1:] = ((1 - s) * cap["z"] + s * cap["eps"]).to(hs)[:, :, 1:]
    if "hidden_states" in kw: kw["hidden_states"] = new; return args, kw
    return (new,) + tuple(args[1:]), kw
pipe.transformer.register_forward_pre_hook(pre_swap, with_kwargs=True)
NB = len(pipe.transformer.blocks); MAP = torch.zeros(NB, GF * GH * GW); CNT = [0]
def xattn(b):
    def h(mod, args, kw, out):
        step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
        if cap["z"] is None or not cond or step not in STEER_STEPS: return
        hs = kw.get("hidden_states", args[0] if args else None); enc = kw.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
        with torch.no_grad():
            q, k, _ = tw._get_qkv_projections(mod, hs, enc)
            q = mod.norm_q(q).unflatten(2, (mod.heads, -1)).transpose(1, 2).float(); k = mod.norm_k(k).unflatten(2, (mod.heads, -1)).transpose(1, 2).float()
            w = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)     # [1, heads, tokens, text]
            MAP[b] += w[0, :, :, AT].sum(-1).mean(0).cpu()
        if b == NB - 1: CNT[0] += 1
        if b == NB - 1 and step == max(STEER_STEPS): raise Stop
    return h
for b in range(NB): pipe.transformer.blocks[b].attn2.register_forward_hook(xattn(b), with_kwargs=True)
for ns in range(3):
    cap.update(z=Z, eps=torch.randn(Z.shape, generator=torch.Generator().manual_seed(100 + ns))); st["mode"] = None
    try: run(P_ANIM, "/dev/null.mp4")
    except Stop: pass
    pipe.maybe_free_model_hooks(); gc.collect(); torch.cuda.empty_cache()
cap["z"] = None; MAP /= CNT[0]
M = MAP.reshape(NB, GF, GH, GW)[:, 1:].mean(1)                     # [blocks, 15, 20], averaged over frames 1..12
torch.save(M, "xattn-animals.pt"); print("captured", round(time.time() - t0), "s", flush=True)

C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) for c in C}
UN = np.clip(sum(FR.values()), 0, 1); an, fo = torch.from_numpy(UN > 0.4), torch.from_numpy(UN < 0.02)
def auc(m): p, n = m[an], m[fo]; return round(float((p[:, None] > n[None, :]).float().mean()), 3)
print("AUC_PER_BLOCK", json.dumps([auc(M[b]) for b in range(NB)]), flush=True)
avg = M.mean(0); print("AUC_ALL_BLOCKS", auc(avg), "per animal", json.dumps({c: round(float((avg[torch.from_numpy(FR[c] > 0.4)][:, None] > avg[fo][None, :]).float().mean()), 3) for c in C}), flush=True)
g = (avg - avg.min()) / (avg.max() - avg.min())                    # no threshold tuning: plain min-max over the painting
print("GATE animals", round(float(g[an].mean()), 3), "forest", round(float(g[fo].mean()), 3), "forest max", round(float(g[fo].max()), 3), flush=True)
cv2.imwrite("xattn-heat.png", (cv2.resize(g.numpy(), (W, H), interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8))
V = torch.load("dirs-zoo.pt")["V"]; mv = torch.stack(list(V.values())).mean(0); mv = mv / mv.norm()
ALL = torch.zeros(GF * GH * GW, dtype=torch.bool); ALL[GH * GW:] = True
gate = g.reshape(1, -1).repeat(GF - 1, 1).reshape(-1, 1)
st.update(mode="steer", mask=ALL, L=15, win=STEER_STEPS)
for push in (20, 32):
    st.update(v=gate * mv, dose=push); run(P_NEUTRAL, f"xattn13-gate-{push}.mp4"); print("RUN gate", push, round(time.time() - t0), "s", flush=True)
print("STEER13DONE", flush=True)
