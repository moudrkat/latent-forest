# Control: the same leave-one-animal-out probe, but on what goes INTO the model (VAE latent, 2x2 patches = the token's raw content).
import torch, numpy as np, cv2, json
GF, GH, GW = 13, 15, 20
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"../../painting/masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) for c in C}
UN = np.clip(sum(FR.values()), 0, 1)
def lab(names):
    f = np.clip(np.zeros((GH, GW)) + sum(FR[n] for n in names), 0, 1); y = np.full(f.shape, -1.0)
    y[f > 0.4] = 1; y[UN < 0.02] = 0
    return torch.from_numpy(np.tile(y.reshape(-1), GF - 1)).float()
def run(X, wd=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-4; Xn = (X - mu) / sd
    def fit(names):
        y = lab(names); k = y >= 0; Xt, yt = Xn[k], y[k]
        w = torch.zeros(Xn.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True); pw = (yt == 0).sum() / (yt == 1).sum()
        opt = torch.optim.LBFGS([w, b], max_iter=200)
        def cl():
            opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, pos_weight=pw) + wd * (w ** 2).sum(); l.backward(); return l
        opt.step(cl); return Xn @ w.detach() + b.detach()
    def auc(s, y): p, n = s[y == 1], s[y == 0]; return round(float((p[:, None] > n[None, :]).float().mean()), 3)
    forest = lab([]) == 0; res = {}
    for c in C:
        s = fit([o for o in C if o != c]); yc = lab([c]); t = (yc == 1) | forest; res[c] = auc(s[t], yc[t])
    tr = ["oranzove", "nahore", "had"]; s = fit(tr); yh = lab([c for c in C if c not in tr]); t = (yh == 1) | forest
    return res, auc(s[t], yh[t])
z = torch.load("out/z.pt")["still"][0, :, 1:]                                   # [48, 12, 30, 40]
X = z.reshape(48, 12, GH, 2, GW, 2).permute(1, 2, 4, 0, 3, 5).reshape(12 * GH * GW, -1).float()
print("INPUT (VAE latent)", *run(X))
H = torch.load("out/still-acts.pt").float(); print("BLOCK 15", *run(H.reshape(-1, H.shape[-1])))
