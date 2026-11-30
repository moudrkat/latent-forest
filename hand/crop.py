import cv2, numpy as np, sys
im = cv2.imread(sys.argv[1]); h, w = im.shape[:2]
lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
# floor colour = median of a thin border strip
b = np.concatenate([lab[:15].reshape(-1,3), lab[-15:].reshape(-1,3), lab[:,:15].reshape(-1,3), lab[:,-15:].reshape(-1,3)])
d = np.linalg.norm(lab - np.median(b, 0), axis=2)
m = (d > 25).astype(np.uint8)*255
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25,25),np.uint8))
m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25,25),np.uint8))
c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
hull = cv2.convexHull(c).reshape(-1,2).astype(np.float32)
s = hull.sum(1); df = hull[:,0]-hull[:,1]
tl, br, tr, bl = hull[s.argmin()], hull[s.argmax()], hull[df.argmax()], hull[df.argmin()]
print("corners", tl, tr, br, bl)
inset = 6
W = int(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl))); H = int(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr)))
M = cv2.getPerspectiveTransform(np.float32([tl,tr,br,bl]), np.float32([[-inset,-inset],[W+inset,-inset],[W+inset,H+inset],[-inset,H+inset]]))
out = cv2.warpPerspective(im, M, (W, H), flags=cv2.INTER_CUBIC)
out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
cv2.imwrite(sys.argv[2], out, [cv2.IMWRITE_JPEG_QUALITY, 95]); print(out.shape)
