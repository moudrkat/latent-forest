import cv2, numpy as np, glob
m = cv2.resize(cv2.imread("../../../painting/masks/mask2-nahore.png", 0), (640, 480)) > 0
m = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
def rd(p):
    c = cv2.VideoCapture(p); f = []
    while True:
        ok, x = c.read()
        if not ok: break
        f.append(cv2.resize(x, (640, 480)).astype(np.float32) / 255)
    return np.stack(f)
P = rd("puppet.mp4"); pz = np.abs(np.diff(P, axis=0)).mean(-1)[:, m].mean(1)
for p in sorted(glob.glob("*.mp4")):
    v = rd(p); d = np.abs(np.diff(v, axis=0)).mean(-1)[:, m].mean(1)
    r = np.corrcoef(d[12:], pz[12:len(d)])[0, 1]
    print(f"{p:26s} early {d[:12].mean():.4f} late {d[12:].mean():.4f}  corr-with-puppet-rhythm(late) {r:+.2f}")
