import cv2, numpy as np
im = cv2.imread("les.jpg"); k = 2.29
src = np.float32([[22,24],[1972,112],[1982,1478],[20,1486]])*k
W, H = 1984*2, 1488*2  # keep aspect ~4:3
M = cv2.getPerspectiveTransform(src, np.float32([[0,0],[W,0],[W,H],[0,H]]))
cv2.imwrite("les-final.jpg", cv2.warpPerspective(im, M, (W,H), flags=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])
