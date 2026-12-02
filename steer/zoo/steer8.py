# Cross test: every creature's mean direction pushed onto every creature's place, and onto a patch of empty forest.
# Plus a random direction of the same size on each place. Push 20.
import time, json, torch, numpy as np, cv2
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer8-results.json"))
d = torch.load("dirs-zoo.pt"); V = d["V"]; C = list(V)
MK = {c: tokmask([c]) for c in C}
# empty forest: the token block (same frames) of bat size farthest from any creature
occ = np.zeros((GH, GW), bool)
for c in C: occ |= MK[c].reshape(GF, GH, GW)[1].numpy()
dist = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 3)
best = None
for y in range(GH - 3):
    for x in range(GW - 4):
        s = dist[y:y + 3, x:x + 4].min()
        if best is None or s > best[0]: best = (s, y, x)
_, by, bx = best; E = np.zeros((GF, GH, GW), bool); E[1:, by:by + 3, bx:bx + 4] = True
MK["les"] = torch.from_numpy(E.reshape(-1)); print("empty forest block (token y,x)", by, bx, "dist", best[0], flush=True)
json.dump(dict(y=int(by), x=int(bx), h=3, w=4), open("empty-block.json", "w"))
g = torch.Generator().manual_seed(0); R = torch.randn(V[C[0]].shape[0], generator=g); R = R / R.norm()
for t in list(MK):
    for src in C + ["random"]:
        st.update(mode="steer", mask=MK[t], L=15, win=STEER_STEPS, v=V[src] if src != "random" else R, dose=20)
        run(P_NEUTRAL, f"zoo8-{src}-on-{t}.mp4"); print("RUN", src, "on", t, round(time.time() - t0), "s", flush=True)
print("STEER8DONE", flush=True)
