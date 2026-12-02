# Gentler doses of the per-creature fields (32 turned the butterfly into a pompom and dissolved the brown one).
import time, json, torch
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer7-results.json"))
d = torch.load("dirs-zoo.pt"); F = d["F"]; C = list(F)
MK = {c: tokmask([c]) for c in C}
U = torch.zeros(GF * GH * GW, dtype=torch.bool)
for c in C: U |= MK[c]
FU = torch.zeros(GF * GH * GW, F[C[0]].shape[1])
for c in C: FU[MK[c]] = F[c]
g = torch.Generator().manual_seed(0); R = torch.randn(int(U.sum()), FU.shape[1], generator=g); R = R / R.norm(dim=1, keepdim=True)
def go(tag, mask, v, push):
    st.update(mode="steer", mask=mask, L=15, win=STEER_STEPS, v=v, dose=push)
    run(P_NEUTRAL, f"zoo7-{tag}.mp4"); print("RUN", tag, round(time.time() - t0), "s", flush=True)
for push in (12, 20):
    go(f"all-field-p{push}", U, FU[U], push); go(f"all-random-p{push}", U, R, push)
    for c in C: go(f"{c}-field-p{push}", MK[c], F[c], push)
print("STEER7DONE", flush=True)
