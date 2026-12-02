# Late motion (frames 12-48) in each creature's region, drift from the painting, and rhythm match with its puppet.
import cv2, numpy as np, glob, json, sys
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
M = {c: cv2.dilate((cv2.resize(cv2.imread(f"../../painting/masks/mask2-{c}.png", 0), (640, 480)) > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for c in C}
def rd(p):
    cap = cv2.VideoCapture(p); f = []
    while True:
        ok, x = cap.read()
        if not ok: break
        f.append(cv2.resize(x, (640, 480)).astype(np.float32) / 255)
    return np.stack(f)
def series(v, c): return np.abs(np.diff(v, axis=0)).mean(-1)[:, M[c]].mean(1)
P = {c: series(rd(f"{c}.mp4"), c) for c in C}
rows = []
for p in ["out/bat2-base.mp4"] + sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "out/zoo6-*.mp4")):
    v = rd(p); r = {"clip": p.split("/")[-1].replace("zoo6-", "").replace("zoo7-", "").replace(".mp4", "")}
    for c in C:
        s = series(v, c); r[c] = round(float(s[12:].mean()), 4)
    rows.append(r)
print(f"{'clip':26s}" + "".join(f"{c:>9s}" for c in C))
for r in rows: print(f"{r['clip']:26s}" + "".join(f"{r[c]:9.4f}" for c in C))
json.dump(rows, open("score6.json", "w"), indent=1)
