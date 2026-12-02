# Is the change MOTION (pixels move, appearance kept) or TRANSFORMATION (appearance changes in place)?
# Per neighbouring frame pair: raw = |f1 - f0|, resid = |f1 - warp(f0, flow)| inside the animal; moved = 1 - resid/raw.
# Also: drift = how far the last frame's animal is from the painting.
import cv2, numpy as np, sys
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
M = {c: cv2.dilate((cv2.resize(cv2.imread(f"../../painting/masks/mask2-{c}.png", 0), (640, 480)) > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for c in C}
def rd(p):
    cap = cv2.VideoCapture(p); f = []
    while True:
        ok, x = cap.read()
        if not ok: break
        f.append(cv2.resize(x, (640, 480)))
    return f
yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
def score(f, c):
    raw = res = flow_mag = 0
    for a, b in zip(f[12:-1], f[13:]):
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        fl = cv2.calcOpticalFlowFarneback(gb, ga, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        wa = cv2.remap(a, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR)
        raw += np.abs(b.astype(np.float32) - a).mean(-1)[M[c]].mean(); res += np.abs(b.astype(np.float32) - wa).mean(-1)[M[c]].mean()
        flow_mag += np.linalg.norm(fl, axis=-1)[M[c]].mean()
    n = len(f) - 13
    drift = np.abs(f[-1].astype(np.float32) - f[0]).mean(-1)[M[c]].mean() / 255
    return raw / n / 255, 1 - res / raw, flow_mag / n, drift
for p in sys.argv[1:]:
    f = rd(p); print(p.split("/")[-1])
    for c in C:
        r, mv, fm, d = score(f, c); print(f"   {c:9s} change {r:.4f}  explained-by-motion {mv:5.2f}  flow {fm:5.2f}px/frame  drift {d:.3f}")
