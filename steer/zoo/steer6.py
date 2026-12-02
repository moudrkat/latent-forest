# Every creature gets its own direction from its own puppet (flap - still at block 15, steps 4-15, 3 noise seeds).
# Steer with: own field, own mean vector; swap test (bat mean on butterfly, butterfly mean on bat); all fields at once; random on all.
import sys, time, json, gc, torch, numpy as np, cv2
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer6-results.json"))
Z = torch.load("zoo/z.pt"); C = [k for k in Z if k != "still"]
MK = {c: tokmask([c]) for c in C}
class Stop(Exception): pass
cap = dict(z=None, eps=None, sum=None, n=0)
def pre_swap(mod, args, kw):
    step = (st["call"] - 1) // 2
    if cap["z"] is None or step not in STEER_STEPS: return
    hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
    s = float(pipe.scheduler.sigmas[step]); new = hs.clone()
    new[:, :, 1:] = ((1 - s) * cap["z"] + s * cap["eps"]).to(hs)[:, :, 1:]
    if "hidden_states" in kw: kw["hidden_states"] = new; return args, kw
    return (new,) + tuple(args[1:]), kw
pipe.transformer.register_forward_pre_hook(pre_swap, with_kwargs=True)
def grab(mod, inp, out):
    step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
    if cap["z"] is not None and cond and step in STEER_STEPS:
        o = out[0].float().cpu(); cap["sum"] = o if cap["sum"] is None else cap["sum"] + o; cap["n"] += 1
        if step == max(STEER_STEPS): raise Stop
pipe.transformer.blocks[15].register_forward_hook(grab)
A = {}
for k in Z:
    cap.update(sum=None, n=0)
    for ns in range(3):
        cap.update(z=Z[k], eps=torch.randn(Z[k].shape, generator=torch.Generator().manual_seed(100 + ns)))
        st["mode"] = None
        try: run(P_NEUTRAL, "/dev/null.mp4")
        except Stop: pass
        pipe.maybe_free_model_hooks(); gc.collect(); torch.cuda.empty_cache()
    A[k] = cap["sum"] / cap["n"]; print("captured", k, round(time.time() - t0), "s", flush=True)
cap["z"] = None
D = {c: (A[c] - A["still"]) for c in C}
F = {c: D[c][MK[c]] / D[c][MK[c]].norm(dim=1).mean() for c in C}        # per-token field on the creature
V = {c: D[c][MK[c]].mean(0) / D[c][MK[c]].mean(0).norm() for c in C}    # one vector
cos = {f"{a}-{b}": round(float(torch.nn.functional.cosine_similarity(V[a], V[b], 0)), 3) for i, a in enumerate(C) for b in C[i + 1:]}
print("COS", json.dumps(cos), flush=True)
torch.save(dict(D={c: D[c][MK[c]] for c in C}, V=V, F=F), "dirs-zoo.pt")
res = []
def go(tag, mask, v, push=32.6):
    st.update(mode="steer", mask=mask, L=15, win=STEER_STEPS, v=v, dose=push)
    run(P_NEUTRAL, f"zoo6-{tag}.mp4"); res.append(dict(tag=tag, push=push)); json.dump(res, open("steer6-results.json", "w"))
    print("RUN", tag, round(time.time() - t0), "s", flush=True)
for c in C:
    if c != "nahore": go(f"{c}-field", MK[c], F[c])
    go(f"{c}-mean", MK[c], V[c])
go("swap-batdir-on-motyl", MK["motyl"], V["nahore"]); go("swap-motyldir-on-bat", MK["nahore"], V["motyl"])
U = torch.zeros(GF * GH * GW, dtype=torch.bool)
for c in C: U |= MK[c]
FU = torch.zeros(GF * GH * GW, F["nahore"].shape[1])
for c in C: FU[MK[c]] = F[c]
go("all-field", U, FU[U])
g = torch.Generator().manual_seed(0); R = torch.randn(int(U.sum()), FU.shape[1], generator=g); R = R / R.norm(dim=1, keepdim=True)
go("all-random", U, R)
print("STEER6DONE", flush=True)
