import cv2, numpy as np, sys
c, tags, outp = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
m = cv2.resize(cv2.imread(f"../../painting/masks/mask2-{c}.png", 0), (640, 480)) > 0
ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(ys.min()-25,0), min(ys.max()+25,480), max(xs.min()-30,0), min(xs.max()+30,640)
rows = []
for t in tags:
    cap = cv2.VideoCapture(t); f = []
    while True:
        ok, x = cap.read()
        if not ok: break
        f.append(cv2.resize(cv2.resize(x, (640, 480))[y0:y1, x0:x1], (200, 150)))
    rows.append(np.concatenate([f[i] for i in range(0, 49, 6)], 1))
cv2.imwrite(outp, np.concatenate(rows, 0))
