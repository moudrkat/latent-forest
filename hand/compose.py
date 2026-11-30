import cv2, numpy as np, json, subprocess, sys
W, H, FPS, SEC = 1920, 1440, 24, 10; N = FPS * SEC
img = cv2.resize(cv2.imread("les-final.jpg"), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
k = 1920 / 1190
def ss(a, b, x): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def bump(t, a, b, e=0.08): return ss(a, a + e, t) * (1 - ss(b - e, b, t))
# ---------- creatures ----------
names = ["oranzove", "hnede", "motyl", "modre", "had", "cervene", "nahore"]
M = {n: cv2.imread(f"mask2-{n}.png", 0) for n in names}
M["hnede"][912:1072, 776:880] = 0
# sequin butterflies (vis-1190 coords, radius)
seq = [(897, 327, 20), (1000, 425, 22), (995, 505, 20), (1150, 555, 20), (1148, 680, 18), (1158, 405, 20)]
seq = [(x * k, y * k, r * k) for x, y, r in seq]
holes = np.zeros((H, W), np.uint8)
MINE = ["modre", "had", "cervene"]   # motyl + netopyr only grow, need no hole
for n in MINE: holes |= cv2.dilate(M[n], np.ones((15, 15), np.uint8))
bg = cv2.inpaint(img.astype(np.uint8), holes, 12, cv2.INPAINT_TELEA).astype(np.float32)
bg = np.where(holes[..., None] > 0, cv2.GaussianBlur(bg, (0, 0), 3), bg)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
class C:
    def __init__(s, n, head=None):
        m = cv2.GaussianBlur(M[n], (0, 0), 1.2).astype(np.float32) / 255
        ys, xs = np.nonzero(M[n]); pad = 80
        s.x0, s.y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
        s.x1, s.y1 = min(xs.max() + pad, W), min(ys.max() + pad, H)
        sl = np.s_[s.y0:s.y1, s.x0:s.x1]
        s.rgb, s.a = img[sl].copy(), m[sl].copy()
        s.X, s.Y = xx[sl] , yy[sl]
        s.cx, s.cy = xs.mean(), ys.mean(); s.bot = ys.max(); s.l, s.r = xs.min(), xs.max()
        s.head = head
    def draw(s, fr, dx, dy):  # dx,dy: displacement fields (dest = src + d) -> sample src = dest - d
        mx, my = (s.X - dx).astype(np.float32), (s.Y - dy).astype(np.float32)
        mx -= s.x0; my -= s.y0
        rgb = cv2.remap(s.rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        a = cv2.remap(s.a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        reg = fr[s.y0:s.y1, s.x0:s.x1]; reg[:] = reg * (1 - a) + rgb * a
        ar = ACC[s.y0:s.y1, s.x0:s.x1]; ar[:] = np.maximum(ar, a[..., 0])
def rot(X, Y, cx, cy, th):
    c, s_ = np.cos(th), np.sin(th)
    return (c * (X - cx) - s_ * (Y - cy) + cx) - X, (s_ * (X - cx) + c * (Y - cy) + cy) - Y
def headw(c, px, py, ux, uy, L):
    return ss(-L, L, (c.X - px) * ux + (c.Y - py) * uy)

mot, mod, had, cer, nah = C("motyl"), C("modre"), C("had"), C("cervene"), C("nahore")
ora_piv, hne_piv = (1150, 885), (800, 905)
mot_axis = 130 * k + 0  # body stick x
def frame_creatures(fr, t):
    # big butterfly: wings only stretch outward (>= original size), gentle
    flap = 0.5 - 0.5 * np.cos(2 * np.pi * 6 * t)
    sx = 1.0 + 0.10 * flap; sy = 1.0 + 0.02 * flap
    mot.draw(fr, (mot.X - mot_axis) * (1 - 1 / sx), (mot.Y - mot.cy) * (1 - 1 / sy))
    # small blue: two hops with squash
    hops = 0
    sq = 1.0
    for a in (0.15, 0.55):
        u = np.clip((t - a) / 0.12, 0, 1); hops += -70 * np.sin(np.pi * u) * (u > 0) * (u < 1)
        sq -= 0.12 * bump(t, a + 0.12, a + 0.17, 0.02) + 0.08 * bump(t, a - 0.04, a, 0.02)
    mod.draw(fr, (mod.X - mod.cx) * (1 / sq - 1) * 0.5, hops + (mod.Y - mod.bot) * (sq - 1))
    # snake: travelling wave
    had.draw(fr, 4 * np.sin(2 * np.pi * 2 * t), 9 * np.sin((had.X - had.l) / 45 - 2 * np.pi * 3 * t) * ss(had.l, had.l + 60, had.X))
    # red: wiggle bursts
    th = 0.12 * np.sin(2 * np.pi * 12 * t) * (bump(t, 0.05, 0.2) + bump(t, 0.5, 0.62) + bump(t, 0.8, 0.9))
    rx, ry = rot(cer.X, cer.Y, cer.cx, cer.bot, th); cer.draw(fr, rx, ry)
    # bat (top right): wings stretch outward, slow
    flap = 0.5 - 0.5 * np.cos(2 * np.pi * 4 * t)
    sx = 1.0 + 0.07 * flap; sy = 1.0 + 0.02 * flap
    nah.draw(fr, (nah.X - nah.cx) * (1 - 1 / sx), (nah.Y - nah.cy) * (1 - 1 / sy))


import sys
hole_a = cv2.GaussianBlur(holes.astype(np.float32) / 255, (0, 0), 4)
cap = cv2.VideoCapture(sys.argv[1]); MF = []
while True:
    ok, f = cap.read()
    if not ok: break
    MF.append(f.astype(np.float32))
mh, mw = MF[0].shape[:2]
seq_idx = list(range(len(MF))) + list(range(len(MF) - 2, 0, -1))   # ping-pong loop
N = len(seq_idx); FPS = 24
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{mw}x{mh}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", sys.argv[2]], stdin=subprocess.PIPE)
for f, mi in enumerate(seq_idx):
    t = f / N
    fr = bg.copy(); ACC = np.zeros((H, W), np.float32)
    frame_creatures(fr, t)
    A = np.maximum(ACC, hole_a)
    dx = 1.5 * mi / (len(MF) - 1)                              # measured drift of the model video
    Mt = np.float32([[mw / W, 0, dx], [0, mh / H, 0]])
    lay = cv2.warpAffine(fr, Mt, (mw, mh), flags=cv2.INTER_AREA)
    al = cv2.warpAffine(A, Mt, (mw, mh), flags=cv2.INTER_LINEAR)[..., None]
    out = MF[mi] * (1 - al) + lay * al
    ff.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
ff.stdin.close(); ff.wait(); print("COMPOSEDONE", N)
