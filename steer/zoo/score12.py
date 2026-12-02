import cv2, numpy as np, glob
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
Mk = {c: cv2.resize(cv2.imread(f"../../painting/masks/mask2-{c}.png", 0), (640, 480)) > 0 for c in C}
A = sum(m.astype(np.uint8) for m in Mk.values()) > 0
far = ~(cv2.dilate(A.astype(np.uint8), np.ones((65, 65), np.uint8)) > 0)
def rd(p):
    cap = cv2.VideoCapture(p); f = []
    while True:
        ok, x = cap.read()
        if not ok: break
        f.append(cv2.resize(x, (640, 480)).astype(np.float32) / 255)
    return np.stack(f)
print(f"{'clip':22s} animals  forest  animals/forest  drift(forest)")
for p in ["out/bat2-base.mp4"] + sorted(glob.glob("out/layer12-*.mp4")):
    v = rd(p); d = np.abs(np.diff(v, axis=0)).mean(-1)[12:]
    a, f = d[:, A].mean(), d[:, far].mean(); dr = np.abs(v[-1] - v[0]).mean(-1)[far].mean()
    print(f"{p[4:-4]:22s} {a:.4f}  {f:.4f}  {a / f:5.2f}  {dr:.3f}")
