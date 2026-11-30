import cv2, numpy as np, sys
cap = cv2.VideoCapture(sys.argv[1]); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
h, w = F[0].shape; print(len(F), w, h)
paint = cv2.cvtColor(cv2.resize(cv2.imread("les-final.jpg"), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
k = w / 1190
regions = {"motyl": (48, 335, 218, 505), "modre": (155, 540, 238, 645), "had": (612, 735, 792, 818),
           "cervene": (778, 745, 888, 835), "nahore": (982, 40, 1172, 142), "cely": (0, 0, 1189, 892)}
for n, b in regions.items():
    x0, y0, x1, y1 = [int(v * k) for v in b]; pad = 30
    x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    out = []
    for i in (0, 30, 60, 90, len(F) - 1):
        (dx, dy), r = cv2.phaseCorrelate(paint[y0:y1, x0:x1], F[i][y0:y1, x0:x1], win)
        out.append(f"{i}:({dx:+.1f},{dy:+.1f}) r{r:.2f}")
    print(n, " ".join(out))
