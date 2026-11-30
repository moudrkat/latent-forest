import cv2, numpy as np
im = cv2.resize(cv2.imread("les-final.jpg"), (1920, 1440), interpolation=cv2.INTER_AREA)
k = 1920 / 1190
boxes = {"motyl": (48, 335, 218, 505), "modre": (155, 540, 238, 645), "had": (612, 735, 792, 818),
         "cervene": (778, 745, 888, 835), "nahore": (982, 40, 1172, 142)}
vis = im.copy()
for name, b in boxes.items():
    x0, y0, x1, y1 = [int(v * k) for v in b]
    m = np.zeros(im.shape[:2], np.uint8); bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(im, m, (x0, y0, x1 - x0, y1 - y0), bg, fg, 8, cv2.GC_INIT_WITH_RECT)
    mm = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mm)
    mm = np.where(lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax(), 255, 0).astype(np.uint8)
    mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mm = np.zeros_like(mm); cv2.drawContours(mm, cs, -1, 255, -1)   # fill holes
    cv2.imwrite(f"mask2-{name}.png", mm)
# brown: tighter feet box
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
blue = ((hsv[..., 0] > 95) & (hsv[..., 0] < 135) & (hsv[..., 1] > 50)).astype(np.uint8) * 255
m = cv2.imread("mask-hnede.png", 0); ox, oy = 565, 710
fb = np.zeros_like(m); fb[oy + 365:oy + 425, ox + 120:ox + 215] = 255
m = cv2.bitwise_and(m, cv2.bitwise_not(cv2.bitwise_and(blue, cv2.bitwise_not(fb))))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
m = np.where(lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax(), 255, 0).astype(np.uint8)
m = cv2.bitwise_or(m, cv2.bitwise_and(cv2.dilate(m, np.ones((41, 41), np.uint8)), cv2.bitwise_and(blue, fb)))
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
cv2.imwrite("mask2-hnede.png", m)
for name in ["oranzove", "hnede", *boxes]:
    mm = cv2.imread(f"mask2-{name}.png", 0)
    cv2.drawContours(vis, cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 3)
cv2.imwrite("creatures-vis.jpg", cv2.resize(vis, (1200, 900)))
