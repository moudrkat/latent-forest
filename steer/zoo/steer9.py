# Rhythm from the steering, not from the model: the bat direction with its sign alternating in time
# (latent frame f gets sign s(f)), so the push says "up, down, up..." instead of one constant "come alive".
import time, json, torch, numpy as np
exec(open("steer4.py").read().split("dim = torch.load")[0].replace("steer4-results.json", "steer9-results.json"))
d = torch.load("dirs-flap.pt"); mv = d["mean_v"] / d["mean_v"].norm(); D = d["D"] / d["D"].norm(dim=1).mean()
fidx = torch.from_numpy(np.nonzero(BAT.numpy())[0] // (GH * GW))          # latent frame of each bat token (1..12)
PAT = {"p2": lambda f: 1.0 if f % 2 else -1.0,                                 # + - + -   (one flap per 8 video frames)
       "p4": lambda f: 1.0 if (f // 2) % 2 else -1.0}                          # + + - -   (one flap per 16 video frames)
def signed(v, pat):
    s = torch.tensor([PAT[pat](int(f)) for f in fidx]).unsqueeze(1)
    return s * (v.unsqueeze(0) if v.dim() == 1 else v)
st.update(mode="steer", mask=BAT, L=15, win=STEER_STEPS)
for tag, v, pat, push in [("mean-p4", mv, "p4", 32.6), ("mean-p2", mv, "p2", 32.6), ("field-p4", D, "p4", 32.6), ("mean-p4", mv, "p4", 20)]:
    st.update(v=signed(v, pat), dose=push)
    log(f"rhythm-{tag}-{push:g}", run(P_NEUTRAL, f"bat9-{tag}-{push:g}.mp4"), push=push)
print("STEER9DONE", flush=True)
