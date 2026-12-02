# Puppet bat that really flaps (wings rotate up/down about the body), 640x480, 49 frames.
# Output: flap.mp4 (flapping) and still.mp4 (painting only) for the steering-direction capture.
import cv2, numpy as np, subprocess
W, H, NF = 640, 480, 49
img = cv2.resize(cv2.imread("../../painting/les-final.jpg"), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
m = cv2.resize(cv2.imread("../../painting/masks/mask2-nahore.png", 0), (W, H), interpolation=cv2.INTER_AREA)
ys, xs = np.nonzero(m > 127); cx, cy = xs.mean(), ys.mean()
a0 = cv2.GaussianBlur((m > 127).astype(np.float32), (0, 0), 0.8)
hole = cv2.dilate((m > 127).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
bg = cv2.inpaint(img.astype(np.uint8), hole, 6, cv2.INPAINT_TELEA).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
body = 0.12 * (xs.max() - xs.min())                       # half-width of the body that does not rotate
def frame(t):
    th = 0.45 * np.sin(2 * np.pi * 3 * t)                 # 3 flaps per clip, +-26 deg
    side = np.sign(xx - cx); r = np.clip((np.abs(xx - cx) - body) / body, 0, 1)   # 0 at body, 1 on wings
    ang = -side * th * r                                  # left wing and right wing mirror
    c, s = np.cos(ang), np.sin(ang)
    px = cx + side * body                                 # shoulder pivot
    sx = c * (xx - px) + s * (yy - cy) + px; sy = -s * (xx - px) + c * (yy - cy) + cy   # inverse rotation
    sx, sy = sx.astype(np.float32), sy.astype(np.float32)
    rgb = cv2.remap(img, sx, sy, cv2.INTER_LINEAR); a = cv2.remap(a0, sx, sy, cv2.INTER_LINEAR)[..., None]
    return bg * (1 - a) + rgb * a
def write(path, fn):
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "16",
                           "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for i in range(NF): ff.stdin.write(np.clip(fn(i / (NF - 1)), 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close(); ff.wait()
write("flap.mp4", frame); write("still.mp4", lambda t: img)
y0, y1, x0, x1 = max(ys.min() - 25, 0), min(ys.max() + 25, H), max(xs.min() - 30, 0), min(xs.max() + 30, W)
cv2.imwrite("flap-strip.jpg", np.concatenate([frame(t)[y0:y1, x0:x1] for t in np.linspace(0, 1 / 3, 6)], 1))
print("ok", cx, cy, xs.min(), xs.max())
