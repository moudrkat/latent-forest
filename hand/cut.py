import cv2, numpy as np
im = cv2.imread("les-final.jpg"); W, H = 1920, 1440
im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
k = W / 1190  # vis (1190 wide) -> 1920
boxes = {"oranzove": (555, 468, 800, 645), "hnede": (378, 490, 545, 695)}
vis = im.copy()
for name, (x0, y0, x1, y1) in boxes.items():
    r = tuple(int(v * k) for v in (x0, y0, x1 - x0, y1 - y0))
    m = np.zeros(im.shape[:2], np.uint8); bg = np.zeros((1, 65)); fg = np.zeros((1, 65))
    cv2.grabCut(im, m, r, bg, fg, 8, cv2.GC_INIT_WITH_RECT)
    mm = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mm)
    mm = np.where(lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax(), 255, 0).astype(np.uint8)
    mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cv2.imwrite(f"mask-{name}.png", mm)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (0, 255, 0), 3)
cv2.imwrite("cut-vis.jpg", vis[int(440*k):int(720*k), int(350*k):int(830*k)])
