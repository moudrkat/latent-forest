# One puppet video per creature (only that one moves), 640x480, 49 frames, + the still painting.
# Same warping as the bat puppet: displacement field d (dest = src + d), sample src = X - d, alpha from the mask.
import cv2, numpy as np, subprocess
W, H, NF = 640, 480, 49
img = cv2.resize(cv2.imread("../../painting/les-final.jpg"), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
def mask(n): return cv2.resize(cv2.imread(f"../../painting/masks/mask2-{n}.png", 0), (W, H), interpolation=cv2.INTER_AREA) > 127
def ss(a, b, x): x = np.clip((x - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def rotd(cx, cy, th, X=xx, Y=yy):   # displacement that rotates by th about (cx, cy)
    c, s = np.cos(th), np.sin(th)
    return c * (X - cx) - s * (Y - cy) + cx - X, s * (X - cx) + c * (Y - cy) + cy - Y

def wings(m, cx, cy, t, amp, flaps):            # bat: wings rotate up/down about the shoulders
    xs = np.nonzero(m)[1]; body = 0.12 * (xs.max() - xs.min())
    th = amp * np.sin(2 * np.pi * flaps * t); side = np.sign(xx - cx)
    r = np.clip((np.abs(xx - cx) - body) / body, 0, 1); ang = -side * th * r; px = cx + side * body
    c, s = np.cos(ang), np.sin(ang)
    return (c * (xx - px) + s * (yy - cy) + px), (-s * (xx - px) + c * (yy - cy) + cy)   # direct src maps

def motion(n, t, m, cx, cy, bot):
    if n == "nahore": return wings(m, cx, cy, t, 0.45, 3)
    if n == "motyl":                            # wings fold toward the body and open again (horizontal squash)
        k = 1 - 0.45 * (0.5 - 0.5 * np.cos(2 * np.pi * 4 * t)); return cx + (xx - cx) / k, yy
    if n == "oranzove":                         # walks a little to the left and back, bobbing at each step
        dx = -18 * np.sin(np.pi * t) ; dy = -3 * np.abs(np.sin(2 * np.pi * 4 * t)); return xx - dx, yy - dy
    if n == "hnede":                            # head/body nods: rotate about the bottom
        dx, dy = rotd(cx, bot, 0.18 * np.sin(2 * np.pi * 2 * t)); return xx - dx, yy - dy
    if n == "modre":                            # two hops
        h = sum(-22 * np.sin(np.pi * np.clip((t - a) / 0.2, 0, 1)) for a in (0.15, 0.6)); return xx, yy - h
    if n == "had":                              # travelling wave along the body
        xs = np.nonzero(m)[1]; dy = 7 * np.sin((xx - xs.min()) / 18 - 2 * np.pi * 3 * t); return xx, yy - dy
    if n == "cervene":                          # wiggles about its feet
        dx, dy = rotd(cx, bot, 0.22 * np.sin(2 * np.pi * 5 * t)); return xx - dx, yy - dy

def write(path, frames):
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "16",
                           "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames: ff.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    ff.stdin.close(); ff.wait()

NAMES = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
sheet = []
for n in NAMES:
    m = mask(n); ys, xs = np.nonzero(m); cx, cy, bot = xs.mean(), ys.mean(), ys.max()
    a0 = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)
    hole = cv2.dilate(m.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(img.astype(np.uint8), hole, 6, cv2.INPAINT_TELEA).astype(np.float32)
    fr = []
    for i in range(NF):
        sx, sy = motion(n, i / (NF - 1), m, cx, cy, bot)
        sx, sy = sx.astype(np.float32), sy.astype(np.float32)
        rgb = cv2.remap(img, sx, sy, cv2.INTER_LINEAR); a = cv2.remap(a0, sx, sy, cv2.INTER_LINEAR)[..., None]
        fr.append(bg * (1 - a) + rgb * a)
    write(f"{n}.mp4", fr)
    y0, y1, x0, x1 = max(ys.min() - 25, 0), min(ys.max() + 25, H), max(xs.min() - 30, 0), min(xs.max() + 30, W)
    row = [cv2.resize(fr[i][y0:y1, x0:x1], (160, 120)) for i in range(0, NF, 6)]
    sheet.append(np.concatenate(row, 1))
write("still.mp4", [img] * NF)
cv2.imwrite("puppets-sheet.jpg", np.concatenate(sheet, 0).astype(np.uint8)); print("ok")
