import numpy as np, cv2, json
f = open("fan.py").read()
YA, YB = np.load("forkA.npy"), np.load("forkB.npy"); gap = json.load(open("fork.json"))["gap"]
S = YA.shape[0]; VH = 768; PW = 768
cap = cv2.VideoCapture("../dream-final.mp4"); ok, fr = cap.read(); VW = fr.shape[1]
allp = np.concatenate([YA.reshape(-1, 2), YB.reshape(-1, 2)]); lo, hi = allp.min(0), allp.max(0); pad = 0.08 * (hi - lo)
PH = 600
def px(p): q = (p - lo + pad) / (hi - lo + 2 * pad); return (int(q[0] * (PW - 1)), int((1 - q[1]) * (PH - 1)))
exec(f[f.index("paint = cv2.resize"):f.index("base = 0.72")])          # palette: FOX, TRUNK, POMPOM, soft, texture, LINEN
base = 0.72 * soft + 0.28 * LINEN + 0.6 * texture
FOX = np.clip((FOX - FOX.mean()) * 1.35 + FOX.mean() + 10, 0, 255); BLUE = np.clip(TRUNK * 1.6, 0, 255)
def curve(img, pts, col, th):
    cv2.polylines(img, [np.array([px(p) for p in pts], np.int32)], False, tuple(float(c) for c in col), th, cv2.LINE_AA)
for s in range(S):
    a = 0.15 + 0.6 * (s / (S - 1))
    for Y, col in ((YB, BLUE), (YA, FOX)):
        lay = base.copy(); curve(lay, Y[s], col, 3 if s in (8, 9) else 2); base = base * (1 - a) + lay * a
curve(base, YA[-1], FOX * 0.6, 7); curve(base, YA[-1], FOX, 4)
curve(base, YB[-1], BLUE * 0.6, 7); curve(base, YB[-1], BLUE, 4)
# sparkline + text, drawn with PIL so the equation can be real typography
from PIL import Image, ImageDraw, ImageFont
base = np.clip(base, 0, 255).astype(np.uint8)
im = Image.fromarray(base[..., ::-1]); dr = ImageDraw.Draw(im)
F = "/usr/share/fonts/truetype/dejavu/"
eq = ImageFont.truetype(F + "DejaVuSerif.ttf", 30); sm = ImageFont.truetype(F + "DejaVuSans.ttf", 18)
ink = (45, 38, 34)
dr.text((PW // 2, 34), "x̂₀ = xₜ − σ·v  ≈  E[ video | xₜ ]", font=eq, fill=ink, anchor="mm")
x0, x1, y0, y1 = 60, PW - 40, PH + 35, VH - 45
dr.line([(x0, y1), (x1, y1)], fill=(110, 100, 95), width=1)
pts = [(x0 + (x1 - x0) * s_ / (S - 1), y1 - (y1 - y0) * min(g, 1.05) / 1.05) for s_, g in enumerate(gap)]
dr.line(pts, fill=ink, width=3, joint="curve")
sx = pts[9][0]; dr.line([(sx, y0 - 5), (sx, y1)], fill=tuple(int(c) for c in POMPOM[::-1] * 0.85), width=3)
dr.text((x0, y1 + 8), "step 1", font=sm, fill=ink); dr.text((x1, y1 + 8), "40", font=sm, fill=ink, anchor="ra")
dr.text((sx + 8, y0 - 4), "10", font=sm, fill=ink)
base = np.array(im)[..., ::-1]
out = np.concatenate([fr, np.clip(base, 0, 255).astype(np.uint8)], 1)
cv2.imwrite("fork.png", out); print("ok")
