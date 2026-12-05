# Ask the model where the animals are, with no examples at all: the prompt contains the word "animals";
# read how much each image token attends to that word in the cross-attention of every block (steps 4-15, 3 noises).
# Then push "come alive" on the whole painting, scaled per token by that map (prompt for the push: neutral, no "animals").
import time, json, gc, torch, numpy as np, cv2
from diffusers.models.transformers import transformer_wan as tw
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer13-results.json"))
P_WORDS = STYLE + "A fox, a bat, a butterfly and a snake among the pompoms and the trees under the sky."
WORDS = ["fox", "bat", "butterfly", "snake", "pompoms", "trees", "sky"]
ids = pipe.tokenizer(P_WORDS, return_tensors="pt").input_ids[0].tolist()
pieces = [pipe.tokenizer.decode([t]) for t in ids]
WT = {}
for w in WORDS:                                   # the word's own token ids, at their LAST occurrence (STYLE also says "pompoms")
    sub = pipe.tokenizer(" " + w, add_special_tokens=False).input_ids
    starts = [i for i in range(len(ids) - len(sub) + 1) if ids[i:i + len(sub)] == sub]
    WT[w] = list(range(starts[-1], starts[-1] + len(sub)))
print("word tokens", {w: [pieces[i] for i in WT[w]] for w in WORDS}, flush=True)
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
NB = len(pipe.transformer.blocks); MAP = {w: torch.zeros(NB, GF * GH * GW) for w in WORDS}; CNT = [0]
def xattn(b):
    def h(mod, args, kw, out):
        step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
        if cap["z"] is None or not cond or step not in STEER_STEPS: return
        hs = kw.get("hidden_states", args[0] if args else None); enc = kw.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
        with torch.no_grad():
            q, k, _ = tw._get_qkv_projections(mod, hs, enc)
            q = mod.norm_q(q).unflatten(2, (mod.heads, -1)).transpose(1, 2).float(); k = mod.norm_k(k).unflatten(2, (mod.heads, -1)).transpose(1, 2).float()
            w = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, dim=-1)     # [1, heads, tokens, text]
            for wd in WORDS: MAP[wd][b] += w[0, :, :, WT[wd]].sum(-1).mean(0).cpu()
        if b == NB - 1: CNT[0] += 1
        if b == NB - 1 and step == max(STEER_STEPS): raise Stop
    return h
for b in range(NB): pipe.transformer.blocks[b].attn2.register_forward_hook(xattn(b), with_kwargs=True)
for ns in range(3):
    cap.update(z=Z, eps=torch.randn(Z.shape, generator=torch.Generator().manual_seed(100 + ns))); st["mode"] = None
    try: run(P_WORDS, "/dev/null.mp4")
    except Stop: pass
    pipe.maybe_free_model_hooks(); gc.collect(); torch.cuda.empty_cache()
cap["z"] = None
M = {w: (MAP[w] / CNT[0]).reshape(NB, GF, GH, GW)[:, 1:].mean(1) for w in WORDS}
torch.save(M, "xattn-words.pt")
C = {"fox": "oranzove", "bat": "nahore", "butterfly": "motyl", "snake": "had"}
ALLA = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) for c in ALLA}
UN = np.clip(sum(FR.values()), 0, 1); fo = torch.from_numpy(UN < 0.02)
def auc(m, pos, neg): p, n = m[pos], m[neg]; return round(float((p[:, None] > n[None, :]).float().mean()), 3)
for w, c in C.items():
    own = torch.from_numpy(FR[c] > 0.4); others = torch.from_numpy(np.clip(sum(FR[o] for o in ALLA if o != c), 0, 1) > 0.4)
    m = M[w][7:16].mean(0)
    print(f"WORD {w:9s} vs forest {auc(m, own, fo)}  vs the other animals {auc(m, own, others)}  (blocks 7-15)", flush=True)
print("STEER19DONE", flush=True)
