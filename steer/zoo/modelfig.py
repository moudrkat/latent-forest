# The model, drawn once in Ch. II, and drawn the same way later: a graphics card holding 30 gold panes (the layers).
from PIL import Image, ImageDraw, ImageFont
S = 2; W, H = 1600 * S, 820 * S
BG, INK, MUT, FOX, GOLD, CARD = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46), (232, 165, 61), (236, 226, 204)
PANE = tuple(int(0.55 * g + 0.45 * b) for g, b in zip(GOLD, BG))
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", int(s * S))
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
d.text((44 * S, 30 * S), "Fig. 2.  The model", font=F(54), fill=INK)
d.text((46 * S, 106 * S), "Wan 2.2: five billion numbers in 30 layers, on one graphics card.", font=F(31, "Italic"), fill=MUT)
gx, gy, gw, gh = 200 * S, 220 * S, 1200 * S, 470 * S
d.rounded_rectangle([gx, gy, gx + gw, gy + gh], radius=22 * S, outline=INK, width=3 * S, fill=CARD)
for k in range(40): d.rectangle([gx + 60 * S + k * 27 * S, gy + gh, gx + 76 * S + k * 27 * S, gy + gh + 22 * S], fill=GOLD)
d.text((gx + 40 * S, gy + 28 * S), "the graphics card, 16 GB", font=F(32), fill=MUT)
n = 30; lx0, lx1, ly0, ly1 = gx + 90 * S, gx + gw - 90 * S, gy + 110 * S, gy + gh - 120 * S
step = (lx1 - lx0) / n; lw = step * 0.62
for b in range(n):
    x = lx0 + b * step; d.rectangle([x, ly0, x + lw, ly1], fill=PANE, outline=INK, width=S)
    if b in (0, 29): d.text((x + lw / 2, ly1 + 14 * S), str(b), font=F(28), fill=MUT, anchor="ma")
d.text(((lx0 + lx1) / 2, ly1 + 14 * S), "30 layers", font=F(30, "Italic"), fill=MUT, anchor="ma")
d.text((gx + gw - 40 * S, gy + 28 * S), "the model, about 5 GB", font=F(32), fill=INK, anchor="ra")
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/f-model.jpg", quality=92); print("model ok")
