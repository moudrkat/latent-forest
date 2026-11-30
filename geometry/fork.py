# Two near-identical inputs, two fans of curves in one plane: where do the futures part?
import torch, numpy as np, cv2, json
torch.manual_seed(0)
def catmull(P, k=8):            # Catmull-Rom through the points, k samples per segment
    Q = np.vstack([P[:1], P, P[-1:]]); out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for u in np.linspace(0, 1, k, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(Q[-2]); return np.array(out)
def smooth3(P): Q = np.vstack([P[:1], P, P[-1:]]); return 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
def load(p):
    D = torch.load(p); X = torch.stack([x[0].float() for x in D["x0"]])[:, :, 1:, 20:40, 17:53]
    S, C, T = X.shape[:3]; return X.permute(0, 2, 1, 3, 4).reshape(S, T, -1)
A, B = load("../dream-x0.pt"), load("../dream-x0-B.pt"); S, T = A.shape[:2]
fin = torch.cat([A[-1], B[-1]]); mu = fin.mean(0)
_, _, V = torch.pca_lowrank(fin - mu, q=4, center=False)
YA = ((A - mu) @ V[:, :2]).numpy(); YB = ((B - mu) @ V[:, :2]).numpy()
# how far apart are the two predicted videos at each step, relative to the final gap
gap = [float((A[s] - B[s]).norm() / (A[-1] - B[-1]).norm()) for s in range(S)]
json.dump(dict(gap=gap), open("fork.json", "w"))
print("gap A-B (relative to final) at steps 1,4,8,12,16,20,30,40:", [round(gap[s - 1], 2) for s in (1, 4, 8, 12, 16, 20, 30, 40)])
YA = np.stack([catmull(smooth3(y)) for y in YA]); YB = np.stack([catmull(smooth3(y)) for y in YB])
np.save("forkA.npy", YA); np.save("forkB.npy", YB)
