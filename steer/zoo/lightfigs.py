# Fig 4 (where the painting is) and Fig 5 (threads) on paper, in the colours of the attention maps. Big type: LinkedIn shows ~750 px wide.
import torch, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from matplotlib.colors import LinearSegmentedColormap
S = 2; GH, GW = 15, 20
BG, INK, MUT, FOX = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46)
GOLD, PLUM, BLUE, CARD = (232, 165, 61), (122, 79, 110), (52, 70, 111), (236, 226, 204)
LPCM = LinearSegmentedColormap.from_list("lp", ["#1d2a44", "#34466f", "#7a4f6e", "#c9633a", "#e8a53d", "#fbe8a6"])
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", int(s * S))
W, H = 1600 * S, 900 * S
def canvas(title, sub):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((44 * S, 30 * S), title, font=F(54), fill=INK); d.text((46 * S, 106 * S), sub, font=F(31, "Italic"), fill=MUT)
    return im, d
def glowline(im, pts, col, width, alpha=1.0):
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(ov).line(pts, fill=col + (255,), width=int(width), joint="curve")
    g = ov.filter(ImageFilter.GaussianBlur(9 * S)); g.putalpha(g.getchannel("A").point(lambda v: int(v * 0.4)))
    ov.putalpha(ov.getchannel("A").point(lambda v: int(v * alpha)))
    return Image.alpha_composite(Image.alpha_composite(im.convert("RGBA"), g), ov).convert("RGB")
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"painting/masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) for c in C}
ANY = np.clip(sum(FR.values()), 0, 1); fox = FR["oranzove"] >= 0.4; forest = ANY < 0.02
paint_src = Image.open("painting/les-final.jpg").convert("RGB")
fy, fx = 9, 11

# ---------- Fig 4: where my painting is
im, d = canvas("Fig. 3.  Where my painting is, inside the model", "640 × 480 pixels, cut into 20 × 15 squares. Each square: 3,072 numbers.")
px, py, pw, ph = 44 * S, 220 * S, 720 * S, 540 * S; cs = pw / GW
im.paste(paint_src.resize((pw, ph), Image.LANCZOS), (px, py))
ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
sx0, sy0 = px + fx * cs, py + fy * cs
for i in range(GW + 1): od.line([(px + i * cs, py), (px + i * cs, py + ph)], fill=(246, 239, 223, 235), width=3 * S)
for j in range(GH + 1): od.line([(px, py + j * cs), (px + pw, py + j * cs)], fill=(246, 239, 223, 235), width=3 * S)
im = Image.alpha_composite(im.convert("RGBA"), ov)
ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)                     # the beam, over the grid
od.polygon([(sx0 + cs, sy0), (900 * S, 220 * S), (900 * S, 760 * S), (sx0 + cs, sy0 + cs)], fill=FOX + (95,))
od.line([(sx0 + cs, sy0), (900 * S, 220 * S)], fill=FOX + (255,), width=2 * S); od.line([(sx0 + cs, sy0 + cs), (900 * S, 760 * S)], fill=FOX + (255,), width=2 * S)
im = Image.alpha_composite(im, ov).convert("RGB"); d = ImageDraw.Draw(im)
d.rectangle([sx0 - 5 * S, sy0 - 5 * S, sx0 + cs + 5 * S, sy0 + cs + 5 * S], outline=BG, width=3 * S)
d.rectangle([sx0 - 2 * S, sy0 - 2 * S, sx0 + cs + 2 * S, sy0 + cs + 2 * S], outline=FOX, width=5 * S)
d.text((px, py + ph + 18 * S), "300 squares", font=F(32, "Italic"), fill=MUT)
cx, cy0, cy1, cw = 900 * S, 220 * S, 760 * S, 52 * S
vals = (np.tanh(np.random.default_rng(7).standard_normal(3072) * 0.8) + 1) / 2
strip = Image.fromarray((LPCM(vals)[:, :3] * 255).astype(np.uint8)[:, None, :]).resize((cw, cy1 - cy0), Image.BOX)
im.paste(strip, (cx, cy0)); d.rectangle([cx, cy0, cx + cw, cy1], outline=INK, width=S)
tx = cx + cw + 22 * S
d.text((tx, cy0 - 6 * S), "one square", font=F(36), fill=FOX); d.text((tx, cy0 + 40 * S), "= 3,072 numbers", font=F(32), fill=INK)
d.text((tx, cy1 - 44 * S), "(drawn, not real)", font=F(26, "Italic"), fill=MUT)
gx, gy, gw, gh = 1160 * S, 440 * S, 400 * S, 280 * S
d.text((gx, gy - 56 * S), "the graphics card", font=F(36), fill=INK)
d.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=16 * S, outline=INK, width=2 * S, fill=CARD)
for k in range(14): d.rectangle([gx + 26 * S + k * 25 * S, gy + gh, gx + 40 * S + k * 25 * S, gy + gh + 16 * S], fill=GOLD)
bx, by, bw, bh = gx + 26 * S, gy + 76 * S, gw - 52 * S, 56 * S
d.text((bx, by - 46 * S), "16 GB of memory", font=F(28), fill=MUT)
d.text((bx, by + bh + 8 * S), "the model, 5 GB", font=F(26), fill=INK)
d.rectangle([bx, by, bx + bw, by + bh], outline=INK, width=S, fill=BG); d.rectangle([bx, by, bx + int(bw * 5 / 16), by + bh], fill=CARD)
PANE = tuple(int(0.55 * g + 0.45 * c) for g, c in zip(GOLD, BG)); pw5 = int(bw * 5 / 16) / 30
for k in range(30): d.rectangle([bx + k * pw5 + 1, by + 4 * S, bx + k * pw5 + pw5 * 0.62, by + bh - 4 * S], fill=PANE, outline=INK, width=1)
d.text((bx, by - 46 * S + 0), "", font=F(28), fill=MUT)
mx = bx + int(bw * 0.7)
d.ellipse([mx - 6 * S, by + bh // 2 - 6 * S, mx + 6 * S, by + bh // 2 + 6 * S], fill=FOX)
d.line([(mx, by + bh // 2), (mx, by + bh + 58 * S)], fill=FOX, width=2 * S)
d.text((bx + bw, by + bh + 62 * S), "my painting, 2 MB", font=F(32, "Italic"), fill=FOX, anchor="ra")
for k in range(5):
    x = tx + 10 * S + k * 30 * S; d.ellipse([x - 5 * S, 600 * S - 5 * S, x + 5 * S, 600 * S + 5 * S], fill=FOX)
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/f-whereis.jpg", quality=92)

# ---------- Fig 5: threads to every word of the sentence
D = torch.load("steer/zoo/out/xattn-full13.pt"); FF = D["F"].numpy()
WORDS = [("The", [46]), ("painted", [47]), ("animals", [48]), ("in", [49]), ("an", [50]), ("enchanted", [51, 52]), ("forest", [53])]
val = {w: (FF[fox][:, ix].sum(1).mean() * 1000, FF[forest][:, ix].sum(1).mean() * 1000) for w, ix in WORDS}
im, d = canvas("Fig. 5.  A square asks the words", "Thread thickness: how much a square asks about each word. Layer 13, measured.")
px, py, pw, ph = 44 * S, 230 * S, 800 * S, 600 * S; cs = pw / GW
im.paste(paint_src.resize((pw, ph), Image.LANCZOS), (px, py))
oy, ox = 4, 15
def sq(y, x, col, w):
    d.rectangle([px + x * cs, py + y * cs, px + (x + 1) * cs, py + (y + 1) * cs], outline=col, width=w * S); return px + (x + 1) * cs, py + (y + 0.5) * cs
p_fox = sq(fy, fx, FOX, 4); p_for = sq(oy, ox, BLUE, 3)
wx = 1060 * S; wy = {w: (222 + 92 * i) * S for i, (w, _) in enumerate(WORDS)}
def curve(p0, p1):
    x0, y0 = p0; x1, y1 = p1; t = np.linspace(0, 1, 140)[:, None]
    P = np.array([[x0, y0], [x0 + 200 * S, y0], [x1 - 200 * S, y1], [x1, y1]])
    B = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
    return [tuple(p) for p in B]
k = 5 * S
for col, p0, j, a in [(BLUE, p_for, 1, 0.75), (FOX, p_fox, 0, 0.9)]:
    for w, _ in WORDS:
        im = glowline(im, curve(p0, (wx - 14 * S, wy[w] + 30 * S)), col, max(1.5 * S, val[w][j] * k), a)
d = ImageDraw.Draw(im)
for w, _ in WORDS:
    big = w == "animals"
    d.text((wx, wy[w] + (30 - (40 if big else 28)) * S), w, font=F(62 if big else 42), fill=FOX if big else INK)
af, ao = val["animals"]
d.text((wx + 280 * S, wy["animals"] - 2 * S), f"fox square  {af:.1f} ‰", font=F(26), fill=FOX)
d.text((wx + 280 * S, wy["animals"] + 32 * S), f"forest square  {ao:.1f} ‰", font=F(26), fill=BLUE)
d.text((wx + 4 * S, 868 * S - 30 * S), "the other words: only a little more", font=F(28, "Italic"), fill=MUT)
def tag(x, y, t, col):
    f = F(30, "Italic"); b = d.textbbox((x, y), t, font=f); d.rounded_rectangle([b[0] - 8 * S, b[1] - 4 * S, b[2] + 8 * S, b[3] + 6 * S], radius=6 * S, fill=BG); d.text((x, y), t, font=f, fill=col)
tag(px + fx * cs - 10 * S, py + (fy + 1) * cs + 12 * S, "fox", FOX); tag(px + ox * cs - 30 * S, py + oy * cs - 50 * S, "forest", BLUE)
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/f-threads.jpg", quality=92)
print("ok", {w: (round(a, 2), round(b, 2)) for w, (a, b) in val.items()})
