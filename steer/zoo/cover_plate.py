# Banner as a naturalist's plate (paper, soft-edged painting, thin ink notes). No title. Every note is a measured fact. 1920x1080,
# all content inside the 1.91:1 feed crop (y 37..1043).
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
BG, INK, MUT, FOX = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46)
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", s)
W, H = 1920, 1080; rng = np.random.default_rng(3)
paper = np.full((H, W, 3), BG, np.float32) + cv2.GaussianBlur(rng.normal(0, 5, (H, W, 1)).astype(np.float32), (0, 0), 1.2)[..., None]
pw, ph = 880, 660; px, py = (W - pw) // 2, 150
paint = np.asarray(Image.open("painting/les-final.jpg").convert("RGB").resize((pw, ph), Image.LANCZOS), np.float32)
m = np.zeros((ph, pw), np.float32); m[34:-34, 34:-34] = 1                       # soft, slightly uneven edge, like a wash on paper
m = cv2.GaussianBlur(m, (0, 0), 16); wob = cv2.GaussianBlur(rng.normal(0, 1, (ph, pw)).astype(np.float32), (0, 0), 22); wob /= np.abs(wob).max()
m = np.clip((m + 0.22 * wob - 0.5) * 5 + 0.5, 0, 1)[..., None]
paper[py:py + ph, px:px + pw] = paper[py:py + ph, px:px + pw] * (1 - m) + paint * m
im = Image.fromarray(paper.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
def centre(c):
    k = cv2.imread(f"painting/masks/mask2-{c}.png", 0); ys, xs = np.where(k > 127); return px + xs.mean() / k.shape[1] * pw, py + ys.mean() / k.shape[0] * ph
def note(c, side, y, head, lines, col=INK):
    ax, ay = centre(c); tx = 60 if side == "l" else px + pw + 50; ex = tx + 400 if side == "l" else tx - 16
    d.line([(ax, ay), (ex, y + 28)], fill=col, width=3); d.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], outline=col, width=2)
    d.text((tx, y), head, font=F(46), fill=col)
    for i, t in enumerate(lines): d.text((tx, y + 64 + i * 42), t, font=F(32, "Italic"), fill=MUT)
note("motyl", "l", 200, "the butterfly", ["found in layers 11 to 14"])
note("hnede", "l", 440, "the wolf", ["brown: no grey paint", "found by “fox” and “bat”"])
note("had", "l", 700, "the snake", ["never found"])
note("nahore", "r", 190, "the bat", ["barely looked at,", "even by “bat”"])
note("oranzove", "r", 440, "the fox", ["4 squares of 300", "found by almost any name"], FOX)
d.text((px + pw + 50, 700), "pompoms", font=F(46), fill=INK); d.text((px + pw + 50, 764), "a great many", font=F(32, "Italic"), fill=MUT)
d.text((W // 2, 880), "Fig. 0.  The animals of one painting, as a video model finds them.", font=F(38, "Italic"), fill=MUT, anchor="ma")
im.save("docs/steer/cover.jpg", quality=93); im.crop((0, 37, W, 1043)).save("/tmp/claude-1000/s/344928457766/scratchpad/cover-feedcrop.jpg", quality=90); print("plate ok")
