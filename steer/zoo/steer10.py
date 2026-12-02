# Steer the WHOLE painting (every token except the given first frame), not just the animals.
# Does the model put the life into the animals by itself?
import time, json, torch, numpy as np
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer10-results.json"))
V = torch.load("dirs-zoo.pt")["V"]; mv = torch.stack(list(V.values())).mean(0); mv = mv / mv.norm()   # "come alive": mean of all 7 puppets
ALL = torch.zeros(GF * GH * GW, dtype=torch.bool); ALL[GH * GW:] = True
g = torch.Generator().manual_seed(0); R = torch.randn(mv.shape[0], generator=g); R = R / R.norm()
st.update(mode="steer", mask=ALL, L=15, win=STEER_STEPS)
for tag, v, push in [("alive", mv, 12), ("alive", mv, 20), ("alive", mv, 32), ("random", R, 20)]:
    st.update(v=v, dose=push); run(P_NEUTRAL, f"whole10-{tag}-{push}.mp4"); print("RUN", tag, push, round(time.time() - t0), "s", flush=True)
print("STEER10DONE", flush=True)
