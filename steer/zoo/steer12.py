# Is there a layer where ONE "come alive" direction, pushed on the whole painting, wakes the animals and not the forest?
# Directions from the same 7 puppets (puppet - still, mean over each animal's tokens, then mean of the 7), at blocks 5, 15, 25.
import time, json, gc, torch, numpy as np
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer12-results.json"))
NB = len(pipe.transformer.blocks); LS = [5, 15, min(25, NB - 2)]; print("blocks", NB, "using", LS, flush=True)
for L in LS:
    if L != 15: pipe.transformer.blocks[L].register_forward_hook(mk(L))
Z = torch.load("zoo/z.pt"); C = [k for k in Z if k != "still"]; MK = {c: tokmask([c]) for c in C}
class Stop(Exception): pass
cap = dict(z=None, eps=None, sum={}, n={})
def pre_swap(mod, args, kw):
    step = (st["call"] - 1) // 2
    if cap["z"] is None or step not in STEER_STEPS: return
    hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
    s = float(pipe.scheduler.sigmas[step]); new = hs.clone()
    new[:, :, 1:] = ((1 - s) * cap["z"] + s * cap["eps"]).to(hs)[:, :, 1:]
    if "hidden_states" in kw: kw["hidden_states"] = new; return args, kw
    return (new,) + tuple(args[1:]), kw
pipe.transformer.register_forward_pre_hook(pre_swap, with_kwargs=True)
def grabber(L):
    def g(mod, inp, out):
        step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
        if cap["z"] is not None and cond and step in STEER_STEPS:
            o = out[0].float().cpu(); cap["sum"][L] = o if L not in cap["sum"] else cap["sum"][L] + o; cap["n"][L] = cap["n"].get(L, 0) + 1
            if L == LS[-1] and step == max(STEER_STEPS): raise Stop
    return g
for L in LS: pipe.transformer.blocks[L].register_forward_hook(grabber(L))
A = {}
for k in Z:
    cap.update(sum={}, n={})
    for ns in range(3):
        cap.update(z=Z[k], eps=torch.randn(Z[k].shape, generator=torch.Generator().manual_seed(100 + ns))); st["mode"] = None
        try: run(P_NEUTRAL, "/dev/null.mp4")
        except Stop: pass
        pipe.maybe_free_model_hooks(); gc.collect(); torch.cuda.empty_cache()
    A[k] = {L: cap["sum"][L] / cap["n"][L] for L in LS}; print("captured", k, round(time.time() - t0), "s", flush=True)
cap["z"] = None
ALIVE, NORM = {}, {}
for L in LS:
    Vs = [(A[c][L] - A["still"][L])[MK[c]].mean(0) for c in C]; Vs = [v / v.norm() for v in Vs]
    a = torch.stack(Vs).mean(0); ALIVE[L] = a / a.norm(); NORM[L] = float(A["still"][L][GH * GW:].norm(dim=1).mean())
    print("layer", L, "token norm", round(NORM[L], 1), "mean cos between animals", round(float(torch.stack([torch.dot(Vs[i], Vs[j]) for i in range(7) for j in range(i + 1, 7)]).mean()), 3), flush=True)
torch.save(dict(alive=ALIVE, norm=NORM), "dirs-layers.pt")
ALL = torch.zeros(GF * GH * GW, dtype=torch.bool); ALL[GH * GW:] = True
for L in LS:
    for rel in (12, 20):                          # same push relative to the token size as 12 / 20 at block 15
        push = rel * NORM[L] / NORM[15]
        st.update(mode="steer", mask=ALL, L=L, win=STEER_STEPS, v=ALIVE[L], dose=push)
        run(P_NEUTRAL, f"layer12-L{L}-r{rel}.mp4"); print("RUN", L, rel, round(push, 1), round(time.time() - t0), "s", flush=True)
print("STEER12DONE", flush=True)
