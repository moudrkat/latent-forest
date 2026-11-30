# The video as a path in latent space: one curve per denoising step, a dot riding the final one.
import torch, numpy as np, cv2, subprocess, sys
torch.manual_seed(0)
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
TOP, PH = 195, 375
def px(p): q = (p - lo + pad) / (hi - lo + 2 * pad); return (int(30 + q[0] * (PW - 61)), int(TOP + (1 - q[1]) * (PH - 1)))
# --- palette and ground taken from the painting itself ---
paint = cv2.resize(cv2.imread("../les-final.jpg"), (VW, VH), interpolation=cv2.INTER_AREA)
def mean_in(mask_name, sel=None):
    m = cv2.resize(cv2.imread(f"../steer/masks/mask2-{mask_name}.png", 0), (VW, VH)) > 0
    px_ = paint[m].astype(np.float32)
    if sel is not None: px_ = px_[sel(px_)]
    return np.median(px_, 0)
FOX = mean_in("oranzove", lambda p: p[:, 2] > p[:, 0] + 60)               # the orange animal (BGR)
hsv = cv2.cvtColor(paint, cv2.COLOR_BGR2HSV)
TRUNK = np.median(paint[(hsv[..., 0] > 100) & (hsv[..., 0] < 125) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60)].astype(np.float32), 0)
POMPOM = np.array([60, 215, 245], np.float32)                               # the yellow pompoms
print("palette BGR fox", FOX.astype(int), "trunk", TRUNK.astype(int))
sq = paint[:, (VW - PW) // 2:(VW - PW) // 2 + PW].astype(np.float32)        # a square of the painting
soft = cv2.GaussianBlur(sq, (0, 0), 45)
texture = sq - cv2.GaussianBlur(sq, (0, 0), 3)                              # brush strokes and canvas weave
LINEN = np.array([200, 212, 222], np.float32)
base = 0.72 * soft + 0.28 * LINEN + 0.6 * texture
yy_, xx_ = np.mgrid[0:VH, 0:PW]; vig = 1 - 0.25 * (((xx_ - PW / 2) / PW) ** 2 + ((yy_ - VH / 2) / VH) ** 2)[..., None] * 2
base = np.clip(base * vig, 0, 255)
FOX = np.clip((FOX - FOX.mean()) * 1.35 + FOX.mean() + 10, 0, 255)
def curve(img, pts, col, th):
    pts = np.array([px(p) for p in pts], np.int32)
    cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
for s in range(S - 1):                                     # the fan: trunk blue early, fox orange late
    a = (s / (S - 1)) ** 1.3
    lay = base.copy(); curve(lay, Y[s], tuple(float(c) for c in TRUNK * (1 - a) + FOX * a), 2)
    base = base * (1 - (0.25 + 0.55 * a)) + lay * (0.25 + 0.55 * a)
curve(base, Y[-1], tuple(float(c) for c in FOX * 0.55), 7)
curve(base, Y[-1], tuple(float(c) for c in FOX), 4)
base = np.clip(base, 0, 255).astype(np.uint8)
import json
from PIL import Image, ImageDraw, ImageFont
gap = json.load(open("fork.json"))["gap"]
im = Image.fromarray(base[..., ::-1]); dr = ImageDraw.Draw(im)
Fd = "/usr/share/fonts/truetype/dejavu/"
eq = ImageFont.truetype(Fd + "DejaVuSerif.ttf", 30); sm = ImageFont.truetype(Fd + "DejaVuSans.ttf", 17)
ink = (45, 38, 34)
dr.text((PW // 2, 28), "x̂₀ = xₜ − σ·v  ≈  E[ video | xₜ, painting, prompt ]", font=ImageFont.truetype(Fd + "DejaVuSerif.ttf", 25), fill=ink, anchor="mm")
lg = ImageFont.truetype(Fd + "DejaVuSans.ttf", 15); lgb = ImageFont.truetype(Fd + "DejaVuSerif.ttf", 16)
LEG = [("xₜ", "what the model sees at step t: the video, buried in noise"),
       ("σ", "how much noise is left, 1 → 0"),
       ("v", "the direction the model says the noise lies in"),
       ("x̂₀", "remove all of it at once: its guess of the finished video"),
       ("≈ E", "that guess is (roughly) the average of every video still possible")]
for i, (sym, txt) in enumerate(LEG):
    y = 58 + i * 21; dr.text((70, y), sym, font=lgb, fill=ink, anchor="lm"); dr.text((110, y), txt, font=lg, fill=ink, anchor="lm")
dr.text((PW // 2, 172), "each curve: that guess at one step, 1 → 40 (animals' region)", font=sm, fill=ink, anchor="mm")
x0, x1, y0, y1 = 60, PW - 40, 615, 715
dr.text((PW // 2, 590), "how far apart two almost identical runs are", font=sm, fill=ink, anchor="mm")
dr.line([(x0, y1), (x1, y1)], fill=(110, 100, 95), width=1)
pts = [(x0 + (x1 - x0) * s_ / (S - 1), y1 - (y1 - y0) * min(g, 1.05) / 1.05) for s_, g in enumerate(gap)]
dr.line(pts, fill=ink, width=3, joint="curve")
sx = pts[9][0]; dr.line([(sx, y0 - 2), (sx, y1)], fill=(245, 215, 60), width=3)
dr.text((x0, y1 + 8), "step 1", font=sm, fill=ink); dr.text((x1, y1 + 8), "step 40", font=sm, fill=ink, anchor="ra")
dr.text((sx + 12, y1 - 32), "← the two runs part here (step 10)", font=sm, fill=ink, anchor="lm")
base = np.array(im)[..., ::-1].copy()
seq = list(range(N)) + list(range(N - 2, 0, -1))           # ping-pong, as in the final video
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{VW + PW}x{VH}",
                       "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", sys.argv[1]], stdin=subprocess.PIPE)
for i in seq:
    t = max(i - 4, 0) / (N - 5) * (T - 1); k = int(min(t, T - 2)); f = t - k   # video frames 1..4 belong to latent frame 1
    p = Y[-1, k] * (1 - f) + Y[-1, k + 1] * f
    panel = base.copy()
    glow = np.zeros_like(panel, np.float32); cv2.circle(glow, px(p), 24, tuple(float(c) for c in POMPOM), -1, cv2.LINE_AA)
    panel = np.clip(panel + cv2.GaussianBlur(glow, (0, 0), 12) * 0.7, 0, 255).astype(np.uint8)
    cv2.circle(panel, px(p), 11, tuple(float(c) for c in POMPOM), -1, cv2.LINE_AA)
    cv2.circle(panel, px(p) , 11, tuple(float(c) for c in POMPOM * 0.6), 2, cv2.LINE_AA)
    ff.stdin.write(np.concatenate([F[i], panel], 1).tobytes())
ff.stdin.close(); ff.wait()
cv2.imwrite("fan.png", base); print("FANDONE")
