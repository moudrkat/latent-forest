import cv2, numpy as np, json
im = cv2.imread("les-final.jpg"); S = 0.5
sm = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_AREA)  # ~1984x1488
lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
out = []
for k, th, amin, amax, op in [(41, 32, 40, 2500, 5), (131, 30, 1500, 9000, 15), (31, 24, 60, 1500, 5)]:
    bg = cv2.medianBlur(sm, k); labbg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.linalg.norm(lab - labbg, axis=2)
    m = (d > th).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (op, op)))
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.contourArea(c)
        if a < amin or a > amax: continue
        (x, y), r = cv2.minEnclosingCircle(c)
        if a / (np.pi * r * r) < 0.62: continue
        x, y, r = x / S, y / S, r / S
        if any((x-a2)**2 + (y-b2)**2 < (max(r, r2))**2 for a2, b2, r2 in out): continue
        out.append([x, y, r])
json.dump(out, open("pompoms.json", "w"))
vis = sm.copy()
for x, y, r in out: cv2.circle(vis, (int(x * S), int(y * S)), int(r * S) + 3, (0, 255, 0), 2)
cv2.imwrite("pompoms-vis.jpg", cv2.resize(vis, None, fx=0.6, fy=0.6))
print(len(out))
