# Lens A numbers: when does the model commit to the motion? (latent space, no decoding)
import torch, json
A = torch.load("dream-x0.pt"); B = torch.load("dream-x0-B.pt")
sig = A["sigma"]
def motion(z):                      # temporal difference = what moves (latent frames 1..30)
    z = z[0, :, 1:].float()
    return z[:, 1:] - z[:, :-1]
def corr(a, b):
    a = a.flatten() - a.mean(); b = b.flatten() - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-8))
# latent grid is 48 x 64 (1024x768 / 16); animals region in 1024x768 frame ~ x 280..840, y 330..630
R = (slice(None), slice(None), slice(20, 40), slice(17, 53))
def bgmask(m):
    m = m.clone(); m[R] = 0; return m
fa = motion(A["x0"][-1]); fb = motion(B["x0"][-1])
rows = []
for k in range(40):
    ma, mb = motion(A["x0"][k]), motion(B["x0"][k])
    rows.append(dict(step=k + 1, sigma=round(sig[k], 3),
        commit_animals=round(corr(ma[R], fa[R]), 3), commit_bg=round(corr(bgmask(ma), bgmask(fa)), 3),
        AvsB_animals=round(corr(ma[R], mb[R]), 3), AvsB_bg=round(corr(bgmask(ma), bgmask(mb)), 3),
        energy_animals=round(float(ma[R].pow(2).mean()), 4)))
json.dump(rows, open("commit.json", "w"), indent=1)
print("step sigma  commit(anim) commit(bg)  A~B(anim) A~B(bg)  energy(anim)")
for r in rows:
    if r["step"] in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 40):
        print(f'{r["step"]:4d} {r["sigma"]:5.3f}   {r["commit_animals"]:+.3f}      {r["commit_bg"]:+.3f}     {r["AvsB_animals"]:+.3f}    {r["AvsB_bg"]:+.3f}    {r["energy_animals"]:.4f}')
