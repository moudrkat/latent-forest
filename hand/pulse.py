import cv2, numpy as np, json, sys, subprocess
K = 1 / 0.3  # vis coords -> full res
im = cv2.imread("les-final.jpg")
P = json.load(open("pompoms.json"))
drop = [(362, 355)]
P = [p for p in P if all((p[0]/K-x)**2 + (p[1]/K-y)**2 > 15**2 for x, y in drop)]
manual = [(545, 85, 17), (970, 140, 18), (625, 676, 14), (775, 330, 13), (243, 765, 19),
          (1080, 258, 8), (1050, 430, 8), (1108, 410, 7), (1078, 465, 7), (1065, 520, 7),
          (45, 700, 9), (117, 745, 9), (160, 775, 7), (205, 770, 8), (195, 655, 7), (105, 685, 9)]
for x, y, r in manual:
    x, y, r = x*K, y*K, r*K
    P = [p for p in P if (p[0]-x)**2 + (p[1]-y)**2 > r**2]
    P.append([x, y, r])
W, H = 1920, 1440; s = W / im.shape[1]
base = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
FPS, SEC = 24, 10; N = FPS * SEC
rng = np.random.default_rng(7)
items = []
for x, y, r in P:
    x, y, r = x*s, y*s, max(r*s*1.15, 4)
    R = int(r * 3.0) + 6
    x0, y0 = int(x) - R, int(y) - R
    if x0 < 0 or y0 < 0 or x0 + 2*R >= W or y0 + 2*R >= H: continue
    patch = base[y0:y0+2*R, x0:x0+2*R].copy()
    yy, xx = np.mgrid[0:2*R, 0:2*R]; dist = np.hypot(xx - (x-x0), yy - (y-y0))
    mask = np.clip((r + 2 - dist) / 3, 0, 1)[..., None]
    col = (patch * mask).sum((0, 1)) / mask.sum()
    halo = np.exp(-(dist / (r * 1.6))**2)[..., None]
    items.append(dict(x=x, y=y, r=r, R=R, x0=x0, y0=y0, patch=patch, mask=mask, col=col, halo=halo,
                      kp=rng.choice([2, 3, 4, 5]), ph=rng.uniform(0, 2*np.pi),
                      kw=rng.choice([1, 2, 3]) * rng.choice([-1, 1]), pw=rng.uniform(0, 2*np.pi),
                      live=rng.random() < 0.25, hop=rng.random() < 0.5, kh=rng.choice([2, 3, 4]), ph2=rng.uniform(0, 2*np.pi)))
print(len(items), "pompoms")
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", sys.argv[1]], stdin=subprocess.PIPE)
for f in range(N):
    t = f / N
    fr = base.copy()
    for it in items:
        p = 0.5 + 0.5 * np.sin(2*np.pi*it["kp"]*t + it["ph"])          # 0..1 pulse
        sc = 1.0 + (0.18 if it["live"] else 0.10) * p
        a = 2*np.pi*it["kw"]*t + it["pw"]; wob = (0.6 if it["live"] else 0.18) * it["r"]
        hopy = -0.9 * it["r"] * max(0.0, np.sin(2*np.pi*it["kh"]*t + it["ph2"]))**3 if (it["live"] and it["hop"]) else 0.0
        cx, cy = it["x"] - it["x0"] + wob*np.cos(a), it["y"] - it["y0"] + wob*np.sin(a) + hopy
        R = it["R"]
        M = np.float32([[sc, 0, cx - sc*(it["x"]-it["x0"])], [0, sc, cy - sc*(it["y"]-it["y0"])]])
        pt = cv2.warpAffine(it["patch"], M, (2*R, 2*R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mk = cv2.warpAffine(it["mask"][..., 0], M, (2*R, 2*R), flags=cv2.INTER_LINEAR)[..., None]
        sl = fr[it["y0"]:it["y0"]+2*R, it["x0"]:it["x0"]+2*R]
        sl[:] = sl * (1 - mk) + pt * (1 + 0.22*p) * mk
        hl = np.roll(np.roll(it["halo"], int(cy - (it["y"]-it["y0"])), 0), int(cx - (it["x"]-it["x0"])), 1)
        sl += hl * (it["col"] * 0.6 + 60) * 0.35 * p
    ff.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
ff.stdin.close(); ff.wait(); print("PULSEDONE")
