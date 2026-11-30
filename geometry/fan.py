# The video as a path in latent space: one curve per denoising step, a dot riding the final one.
import torch, numpy as np, cv2, subprocess, sys
D = torch.load("../dream-x0.pt")
X = torch.stack([x[0].float() for x in D["x0"]])          # 40 steps x C x T x h x w
X = X[:, :, 1:, 20:40, 17:53]                             # skip frame 0 (the encoded painting); animals region only
S, C, T, h, w = X.shape
P = X.permute(0, 2, 1, 3, 4).reshape(S * T, -1)           # every (step, latent frame) is one point
mu = P[-T:].mean(0)                                       # centre on the final video
U, Sv, V = torch.pca_lowrank(P[-T:] - mu, q=4, center=False)   # plane spanned by the FINAL video's own motion
Y = ((P - mu) @ V[:, :2]).reshape(S, T, 2).numpy()
ev = (Sv[:2] ** 2 / (Sv ** 2).sum()).numpy(); print("final-video variance in the plane: %.0f%% + %.0f%%" % tuple(100 * ev))
def catmull(P, k=8):            # Catmull-Rom through the points, k samples per segment
    Q = np.vstack([P[:1], P, P[-1:]]); out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for u in np.linspace(0, 1, k, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(Q[-2]); return np.array(out)
def smooth3(P): Q = np.vstack([P[:1], P, P[-1:]]); return 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
Y = np.stack([catmull(smooth3(Y[s_])) for s_ in range(S)]); T = Y.shape[1]
np.save("fan.npy", Y)

cap = cv2.VideoCapture("../dream-final.mp4"); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
N = len(F); VH, VW = F[0].shape[:2]; PW = VH                    # square panel
lo, hi = Y.reshape(-1, 2).min(0), Y.reshape(-1, 2).max(0); pad = 0.08 * (hi - lo)
def px(p): q = (p - lo + pad) / (hi - lo + 2 * pad); return (int(q[0] * (PW - 1)), int((1 - q[1]) * (VH - 1)))
BG = np.array([28, 22, 18], np.uint8)
base = np.zeros((VH, PW, 3), np.uint8); base[:] = BG
gold = np.array([80, 190, 255], np.float32); grey = np.array([120, 110, 100], np.float32)
def curve(img, pts, col, th):
    pts = np.array([px(p) for p in pts], np.int32)
    cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
for s in range(S - 1):                                     # the fan: early steps grey and faint, late steps warm
    a = (s / (S - 1)) ** 1.5
    col = tuple(int(c) for c in (grey * (1 - a) + gold * a) * (0.35 + 0.5 * a))
    curve(base, Y[s], col, 1)
curve(base, Y[-1], (90, 200, 255), 3)
seq = list(range(N)) + list(range(N - 2, 0, -1))           # ping-pong, as in the final video
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW + PW}x{VH}",
                       "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", sys.argv[1]], stdin=subprocess.PIPE)
for i in seq:
    t = max(i - 4, 0) / (N - 5) * (T - 1); k = int(min(t, T - 2)); f = t - k   # video frames 1..4 belong to latent frame 1
    p = Y[-1, k] * (1 - f) + Y[-1, k + 1] * f
    panel = base.copy()
    glow = np.zeros_like(panel, np.float32); cv2.circle(glow, px(p), 22, (90, 200, 255), -1, cv2.LINE_AA)
    panel = np.clip(panel + cv2.GaussianBlur(glow, (0, 0), 10) * 0.8, 0, 255).astype(np.uint8)
    cv2.circle(panel, px(p), 7, (255, 255, 255), -1, cv2.LINE_AA)
    ff.stdin.write(np.concatenate([F[i], panel], 1).tobytes())
ff.stdin.close(); ff.wait()
cv2.imwrite("fan.png", base); print("FANDONE")
