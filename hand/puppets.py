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
for n in names: holes |= cv2.dilate(M[n], np.ones((9, 9), np.uint8))
for x, y, r in seq: cv2.circle(holes, (int(x), int(y)), int(r * 1.15), 255, -1)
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
def rot(X, Y, cx, cy, th):
    c, s_ = np.cos(th), np.sin(th)
    return (c * (X - cx) - s_ * (Y - cy) + cx) - X, (s_ * (X - cx) + c * (Y - cy) + cy) - Y
def headw(c, px, py, ux, uy, L):
    return ss(-L, L, (c.X - px) * ux + (c.Y - py) * uy)

ora, hne = C("oranzove"), C("hnede")
mot, mod, had, cer, nah = C("motyl"), C("modre"), C("had"), C("cervene"), C("nahore")
ora_piv, hne_piv = (1150, 885), (800, 905)
mot_axis = 130 * k + 0  # body stick x
def frame_creatures(fr, t):
    # orange: look around, walk forward, sniff, back up; breathing
    walk = 34 * (ss(0.18, 0.38, t) - ss(0.62, 0.85, t))
    steps = 6 * np.abs(np.sin(np.pi * 6 * t)) * (bump(t, 0.18, 0.38, 0.02) + bump(t, 0.62, 0.85, 0.02))
    th = 0.10 * np.sin(2 * np.pi * 2 * t) * (1 - bump(t, 0.40, 0.60)) + 0.16 * bump(t, 0.40, 0.60)   # nod down to sniff
    w = headw(ora, *ora_piv, 1, -0.3, 40)
    rx, ry = rot(ora.X, ora.Y, *ora_piv, th)
    br = 1 + 0.015 * np.sin(2 * np.pi * 3 * t)
    ora.draw(fr, walk + w * rx, -steps + w * ry + (ora.Y - ora.bot) * (br - 1))
    # brown: nod, breathe, small shuffle
    th = -0.12 * np.sin(2 * np.pi * 3 * t + 1) * (0.5 + 0.5 * np.sin(2 * np.pi * t))
    w = headw(hne, *hne_piv, 0.4, -1, 35)
    rx, ry = rot(hne.X, hne.Y, *hne_piv, th)
    sh = 10 * np.sin(2 * np.pi * t + 2)
    br = 1 + 0.02 * np.sin(2 * np.pi * 3 * t + 0.5)
    hne.draw(fr, sh + w * rx, w * ry + (hne.Y - hne.bot) * (br - 1))
    # big butterfly: flapping (scale x around body), flight in the middle
    fl = bump(t, 0.35, 0.75, 0.1)
    flap = np.abs(np.cos(np.pi * (8 + 0) * t)) ** 0.7
    sx = 0.55 + 0.45 * flap * (0.4 + 0.6 * fl) + 0.6 * (1 - (0.4 + 0.6 * fl)) * 0.75
    fx = 90 * np.sin(2 * np.pi * (t - 0.35) / 0.4) * fl; fy = -110 * fl + 15 * np.sin(2 * np.pi * 4 * t) * fl
    mot.draw(fr, (mot.X - mot_axis) * (1 - 1 / sx) + fx, fy)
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
    # top-right winged: slow flaps around centre
    sx = 0.8 + 0.2 * np.cos(2 * np.pi * 5 * t)
    nah.draw(fr, (nah.X - nah.cx) * (1 - 1 / sx), -6 * np.sin(2 * np.pi * 5 * t))

# sequins
S = []
rng = np.random.default_rng(3)
for i, (x, y, r) in enumerate(seq):
    R = int(r * 1.3); x0, y0 = int(x) - R, int(y) - R
    patch = img[y0:y0 + 2 * R, x0:x0 + 2 * R].copy()
    Y_, X_ = np.mgrid[0:2 * R, 0:2 * R]; d = np.hypot(X_ - R, Y_ - R)
    S.append(dict(x=x, y=y, R=R, patch=patch, mask=np.clip((r + 3 - d) / 4, 0, 1).astype(np.float32),
                  kf=int(rng.choice([5, 6, 7, 8])), ph=rng.uniform(0, 6.28), fly=i in (0, 3)))
def frame_sequins(fr, t):
    for i, s in enumerate(S):
        R = s["R"]; fl = bump(t, 0.2 + 0.3 * (i == 3), 0.55 + 0.3 * (i == 3), 0.08) if s["fly"] else 0
        f = 0.25 + 0.75 * np.abs(np.cos(np.pi * s["kf"] * (1 + 2 * fl) * t + s["ph"]))
        u = (t - (0.2 + 0.3 * (i == 3))) / 0.35
        ox = 140 * np.sin(2 * np.pi * u) * fl * (1 if i == 0 else -1); oy = -90 * np.sin(np.pi * u) * fl
        Mx = np.float32([[f, 0, R * (1 - f)], [0, 1, 0]])
        p = cv2.warpAffine(s["patch"], Mx, (2 * R, 2 * R)); m = cv2.warpAffine(s["mask"], Mx, (2 * R, 2 * R))[..., None]
        x0, y0 = int(s["x"] + ox) - R, int(s["y"] + oy) - R
        if x0 < 0 or y0 < 0 or x0 + 2 * R > W or y0 + 2 * R > H: continue
        reg = fr[y0:y0 + 2 * R, x0:x0 + 2 * R]; reg[:] = reg * (1 - m) + p * (1 + 0.15 * (1 - f)) * m

# pompoms (from pulse.py logic), skipping those on creatures
exec(open("pulse_items.py").read())

ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", sys.argv[1]], stdin=subprocess.PIPE)
for f in range(N):
    t = f / N; fr = bg.copy()
    frame_creatures(fr, t); frame_sequins(fr, t); frame_pompoms(fr, t)
    ff.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
ff.stdin.close(); ff.wait(); print("PUPPETSDONE")
