# Bat direction from a run where the bat REALLY flaps: my puppet video.
# Encode puppet (flapping) and the still painting with the VAE, feed each, noised to the sampler's own sigma, into the
# transformer at steps 4-15 (same noise for both), and take block-15 activations on the bat tokens.
# flap - still = (a) one mean vector, (b) a per-token, per-frame field (keeps WHEN and WHERE the wing moves).
# Then steer the neutral prompt with each, as in steer4 (random control there: 0.006 at push 32, 0.020 at 65).
import sys, time, json, torch, numpy as np, cv2
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer5-results.json"))

Z = torch.load("flap/z.pt")
print("latent", tuple(Z["flap"].shape), "flap-still latent diff on bat", float((Z["flap"] - Z["still"]).abs().mean()), flush=True)

class Stop(Exception): pass
cap = dict(z=None, eps=None, out=[])
def pre_swap(mod, args, kw):
    step = (st["call"] - 1) // 2
    if cap["z"] is None or step not in STEER_STEPS: return
    hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
    s = float(pipe.scheduler.sigmas[step])
    new = hs.clone(); x = ((1 - s) * cap["z"] + s * cap["eps"]).to(hs)
    new[:, :, 1:] = x[:, :, 1:]                      # frame 0 stays the given image
    if "hidden_states" in kw: kw["hidden_states"] = new; return args, kw
    return (new,) + tuple(args[1:]), kw
pipe.transformer.register_forward_pre_hook(pre_swap, with_kwargs=True)
def grab(mod, inp, out):
    step, cond = (st["call"] - 1) // 2, (st["call"] - 1) % 2 == 0
    if cap["z"] is not None and cond and step in STEER_STEPS:
        cap["out"].append(out[0, BAT.to(out.device)].float().cpu())        # [bat tokens, dim]
        if step == max(STEER_STEPS): raise Stop
pipe.transformer.blocks[15].register_forward_hook(grab)

acts = {}
for k in ("flap", "still"):
    acts[k] = []
    for ns in range(3):
        cap.update(z=Z[k], eps=torch.randn(Z[k].shape, generator=torch.Generator().manual_seed(100 + ns)), out=[])
        st["mode"] = None
        try: run(P_NEUTRAL, "/dev/null.mp4")
        except Stop: pass
        pipe.maybe_free_model_hooks(); import gc; gc.collect(); torch.cuda.empty_cache()   # aborted run leaves the transformer on the GPU
        acts[k].append(torch.stack(cap["out"]))                              # [steps, tokens, dim]
    acts[k] = torch.stack(acts[k])                                           # [seeds, steps, tokens, dim]
cap["z"] = None
D = (acts["flap"] - acts["still"]).mean((0, 1))                              # [tokens, dim]
mean_v = D.mean(0)
old = torch.load("dirs-bat.pt")["bat"]
print("|mean_v|", float(mean_v.norm()), "per-token |D| mean", float(D.norm(dim=1).mean()),
      "cos(mean_v, old bat dir)", float(torch.nn.functional.cosine_similarity(mean_v, old, 0)), flush=True)
torch.save(dict(D=D, mean_v=mean_v), "dirs-flap.pt")

st["mode"] = "steer"; st["mask"] = BAT; st["L"] = 15; st["win"] = STEER_STEPS
# per-token field: patch the steer hook by giving v the shape [tokens, dim] (out[:, m] += dose * v broadcasts)
for kind, push in [("mean", 32.6), ("mean", 65.1), ("field", 32.6), ("field", 65.1)]:
    if kind == "mean": st["v"] = mean_v / mean_v.norm()
    else: st["v"] = D / D.norm(dim=1).mean()
    st["dose"] = push
    log(f"flap-{kind}-p{push:g}", run(P_NEUTRAL, f"bat5-{kind}-p{push:g}.mp4"), push=push)
print("STEER5DONE", flush=True)
