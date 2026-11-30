import cv2, numpy as np
im = cv2.resize(cv2.imread("les-final.jpg"), (1920, 1440), interpolation=cv2.INTER_AREA)
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
blue = ((hsv[..., 0] > 95) & (hsv[..., 0] < 135) & (hsv[..., 1] > 50)).astype(np.uint8) * 255
ox, oy = 565, 710   # crop origin in 1920 frame (cut-vis coords + this)
feet = {"oranzove": (420, 265, 590, 330), "hnede": (90, 340, 230, 425)}
vis = im.copy()
for name, (x0, y0, x1, y1) in feet.items():
    m = cv2.imread(f"mask-{name}.png", 0)
    fb = np.zeros_like(m); fb[oy + y0:oy + y1, ox + x0:ox + x1] = 255
    m = cv2.bitwise_and(m, cv2.bitwise_not(cv2.bitwise_and(blue, cv2.bitwise_not(fb))))
    m = cv2.bitwise_or(m, cv2.bitwise_and(blue, fb))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 1500]
    m = np.isin(lab, keep).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cv2.imwrite(f"mask2-{name}.png", m)
    cv2.drawContours(vis, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 3)
cv2.imwrite("cut-vis2.jpg", vis[oy:oy + 450, ox:ox + 775])
