# Does the model know where the animals are? 1) linear probe on block-15 activations of the still painting,
# leave-one-animal-out. 2) Probe taught on 3 animals only gates a whole-painting "come alive" push:
# do the 4 animals it never saw wake up more than the forest?
import time, json, torch, numpy as np, cv2
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer11-results.json"))
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
def frac(n):
    m = cv2.imread(f"masks/mask2-{n}.png", 0).astype(np.float32) / 255
    return cv2.resize(m, (GW, GH), interpolation=cv2.INTER_AREA)
FR = {c: frac(c) for c in C}; UN = np.clip(sum(FR.values()), 0, 1)
Z = torch.load("zoo/z.pt")["still"]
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
import os
if os.path.exists('still-acts.pt'): HA = torch.load('still-acts.pt').float()
else:
    for ns in range(3):
        cap.update(z=Z, eps=torch.randn(Z.shape, generator=torch.Generator().manual_seed(100 + ns))); st["mode"] = None
        try: run(P_NEUTRAL, "/dev/null.mp4")
        except Stop: pass
        pipe.maybe_free_model_hooks(); import gc; gc.collect(); torch.cuda.empty_cache()
    cap["z"] = None
    HA = (cap["sum"] / cap["n"]).reshape(GF, GH, GW, -1)[1:]            # [12 frames, 15, 20, dim], frame 0 is the given image
    torch.save(HA.half(), "still-acts.pt"); print("captured", round(time.time() - t0), "s", flush=True)

X = HA.reshape(-1, HA.shape[-1]); mu, sd = X.mean(0), X.std(0) + 1e-4; Xn = (X - mu) / sd
def lab(names):                                                     # 1 animal, 0 forest, -1 ambiguous; per token, all 12 frames
    f = np.clip(np.zeros((GH, GW)) + sum(FR[n] for n in names), 0, 1); y = np.full(f.shape, -1.0)
    y[f > 0.4] = 1; y[UN < 0.02] = 0
    return torch.from_numpy(np.tile(y.reshape(-1), GF - 1)).float()
def fit(names, wd=1e-2):
    y = lab(names); keep = y >= 0; Xt, yt = Xn[keep], y[keep]
    w = torch.zeros(Xn.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    pw = (yt == 0).sum() / (yt == 1).sum()
    opt = torch.optim.LBFGS([w, b], max_iter=200)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, pos_weight=pw) + wd * (w ** 2).sum()
        l.backward(); return l
    opt.step(closure); return w.detach(), b.detach()
def auc(s, y):
    p, n = s[y == 1], s[y == 0]; return float((p[:, None] > n[None, :]).float().mean())
res = {}
forest = lab([]) == 0
for c in C:                                                        # leave one animal out
    others = [o for o in C if o != c]; w, b = fit(others); s = Xn @ w + b
    yc = lab([c]); test = (yc == 1) | forest
    res[c] = round(auc(s[test], yc[test]), 3)
print("LOO_AUC", json.dumps(res), flush=True)

TRAIN = ["oranzove", "nahore", "had"]; HELD = [c for c in C if c not in TRAIN]
w, b = fit(TRAIN); s = Xn @ w + b; p = torch.sigmoid(s)
yh = lab(HELD); test = (yh == 1) | forest
print("HELDOUT_AUC", round(auc(s[test], yh[test]), 3), flush=True)
P = p.reshape(GF - 1, GH, GW); torch.save(dict(p=P, train=TRAIN, w=w, b=b, mu=mu, sd=sd), "probe-gate.pt")
heat = cv2.resize(P.mean(0).numpy(), (W, H), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("probe-heat.png", (heat * 255).astype(np.uint8))

V = torch.load("dirs-zoo.pt")["V"]; mv = torch.stack(list(V.values())).mean(0); mv = mv / mv.norm()
ALL = torch.zeros(GF * GH * GW, dtype=torch.bool); ALL[GH * GW:] = True
gate = P.reshape(-1, 1)                                             # tokens of frames 1..12, in order
st.update(mode="steer", mask=ALL, L=15, win=STEER_STEPS)
for push in (20, 32, 48):
    st.update(v=gate * mv, dose=push); run(P_NEUTRAL, f"probe11-gate-{push}.mp4"); print("RUN gate", push, round(time.time() - t0), "s", flush=True)
print("STEER11DONE", flush=True)
