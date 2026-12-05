# Fig 4b: cross-attention as a schematic (no results): one square asks the words; turned around, one word gives a map.
import numpy as np
from PIL import Image, ImageDraw, ImageFont
S = 2; W, H = 1600 * S, 900 * S; GH, GW = 15, 20
BG, INK, MUT, FOX, GOLD, CARD = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46), (232, 165, 61), (236, 226, 204)
PANE = tuple(int(0.55 * g + 0.45 * b) for g, b in zip(GOLD, BG))
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", int(s * S))
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
d.text((44 * S, 30 * S), "Fig. 4b — the question every square asks", font=F(54), fill=INK)
d.text((46 * S, 106 * S), "This happens in every layer. The grown-ups call it cross-attention.", font=F(31, "Italic"), fill=MUT)
paint = Image.open("painting/les-final.jpg").convert("RGB")
def grid(px, py, pw, lw):
    cs = pw / GW
    for i in range(GW + 1): d.line([(px + i * cs, py), (px + i * cs, py + cs * GH)], fill=BG, width=lw)
    for j in range(GH + 1): d.line([(px, py + j * cs), (px + pw, py + j * cs)], fill=BG, width=lw)
    return cs
words = ["The", "painted", "animals", "in", "an", "enchanted", "forest"]
def bez(p0, p1, col, wd):
    t = np.linspace(0, 1, 100)[:, None]; P = np.array([p0, (p0[0] + 150 * S, p0[1]), (p1[0] - 150 * S, p1[1]), p1])
    B = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]; d.line([tuple(p) for p in B], fill=col, width=wd, joint="curve")
# --- 1: one square asks every word
y1 = 190 * S; d.text((44 * S, y1), "1.  One square asks every word:", font=F(34), fill=INK)
px, py, pw = 60 * S, y1 + 64 * S, 320 * S; ph = pw * 3 // 4
im.paste(paint.resize((pw, ph), Image.LANCZOS), (px, py)); cs = grid(px, py, pw, S)
sx, sy = px + 11 * cs, py + 9 * cs; d.rectangle([sx - 2 * S, sy - 2 * S, sx + cs + 2 * S, sy + cs + 2 * S], outline=FOX, width=4 * S)
wx = 900 * S; wy0 = py - 6 * S; dy = (ph + 12 * S) / 7
for i, w in enumerate(words):
    y = wy0 + i * dy; bez((sx + cs + 2 * S, sy + cs / 2), (wx - 14 * S, y + 22 * S), FOX, 2 * S); d.text((wx, y), w, font=F(34), fill=INK)
qx, qy = 440 * S, py + 18 * S; d.rounded_rectangle([qx - 14 * S, qy - 6 * S, qx + 300 * S, qy + 104 * S], radius=10 * S, fill=BG, outline=FOX, width=2 * S)
d.text((qx, qy), "“which of you", font=F(36, "Italic"), fill=FOX); d.text((qx, qy + 46 * S), "is about me?”", font=F(36, "Italic"), fill=FOX)
d.text((1130 * S, py + 30 * S), "Each word answers", font=F(30), fill=INK); d.text((1130 * S, py + 72 * S), "with a number:", font=F(30), fill=INK)
d.text((1130 * S, py + 126 * S), "how much the square", font=F(28, "Italic"), fill=MUT); d.text((1130 * S, py + 164 * S), "should take from it.", font=F(28, "Italic"), fill=MUT)
# --- 2: turn it around
y2 = 560 * S; d.line([(44 * S, y2 - 26 * S), (W - 44 * S, y2 - 26 * S)], fill=(205, 194, 172), width=S)
d.text((44 * S, y2), "2.  Turn it around. Pick one word, and ask every square:", font=F(34), fill=INK)
gy = y2 + 70 * S; d.text((60 * S, gy + 50 * S), "animals", font=F(60), fill=FOX)
ax = 330 * S; d.line([(ax, gy + 92 * S), (ax + 110 * S, gy + 92 * S)], fill=INK, width=2 * S); d.polygon([(ax + 110 * S, gy + 84 * S), (ax + 124 * S, gy + 92 * S), (ax + 110 * S, gy + 100 * S)], fill=INK)
gx, gw = 500 * S, 300 * S; gh = gw * 3 // 4
d.rectangle([gx, gy, gx + gw, gy + gh], fill=CARD); c2 = grid(gx, gy, gw, S); d.rectangle([gx, gy, gx + gw, gy + gh], outline=INK, width=S)
d.text((gx + gw / 2, gy + gh / 2), "?", font=F(110), fill=MUT, anchor="mm")
d.text((860 * S, gy + 20 * S), "Colour each of the 300 squares", font=F(30), fill=INK); d.text((860 * S, gy + 62 * S), "by how much it asks about the word.", font=F(30), fill=INK)
d.text((860 * S, gy + 126 * S), "That is a map of where the model", font=F(28, "Italic"), fill=MUT); d.text((860 * S, gy + 164 * S), "looks for “animals”. One map per layer.", font=F(28, "Italic"), fill=MUT)
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/f-xattn.jpg", quality=93); print("xattn ok")
