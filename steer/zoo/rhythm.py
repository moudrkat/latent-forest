# Does the bat follow the imposed rhythm? Latent frame f (1..12) covers video frames 4f-3..4f.
# Signal: per video frame, bat-region difference from the clip's mean bat; project onto (mean of '+' frames - mean of '-' frames)
# of THE SAME clip is circular, so instead: corr of the frame-to-frame motion with |d pattern/dt| (motion peaks at sign flips).
import cv2, numpy as np, sys
m = cv2.dilate((cv2.resize(cv2.imread("../../painting/masks/mask2-nahore.png", 0), (640, 480)) > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
def rd(p):
    cap = cv2.VideoCapture(p); f = []
    while True:
        ok, x = cap.read()
        if not ok: break
        f.append(cv2.resize(x, (640, 480)).astype(np.float32)[m].ravel() / 255)
    return np.stack(f)
def pattern(name):
    s = np.zeros(49)
    for t in range(1, 49):
        f = (t + 3) // 4
        s[t] = (1 if f % 2 else -1) if name == "p2" else (1 if (f // 2) % 2 else -1)
    return s
for p in sys.argv[1:]:
    v = rd(p); mot = np.abs(np.diff(v, axis=0)).mean(1)          # motion between t and t+1
    out = [p.split("/")[-1]]
    for name in ("p2", "p4"):
        s = pattern(name); flips = np.abs(np.diff(s)) > 0         # where the sign flips
        out.append(f"{name}: motion at flips {mot[flips].mean():.4f} vs elsewhere {mot[~flips].mean():.4f}")
        # appearance: does the bat look alike in all '+' frames and differ from '-' frames?
        X = v[1:] - v[1:].mean(0); pl, mi = X[s[1:] > 0].mean(0), X[s[1:] < 0].mean(0)
        proj = X @ (pl - mi); r = np.corrcoef(proj, s[1:])[0, 1]
        out.append(f"corr(look, {name}) {r:+.2f}")
    print("  ".join(out))
