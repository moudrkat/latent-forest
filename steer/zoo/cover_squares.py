# Cover for the article: the painting as the model holds it (grid, one square on the fox, its 3,072 numbers). Shows the search, not the result.
# 1920x1080, everything inside the 1.91:1 feed crop (y 37..1043). Run paper.py on it once afterwards.
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.colors import LinearSegmentedColormap
S = 2; W, H = 1920 * S, 1080 * S; GW, GH = 20, 15; fy, fx = 9, 11
BG, INK, MUT, FOX = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46)
LPCM = LinearSegmentedColormap.from_list("lp", ["#1d2a44", "#34466f", "#7a4f6e", "#c9633a", "#e8a53d", "#fbe8a6"])
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", int(s * S))
im = Image.new("RGB", (W, H), BG)
ph = 760 * S; pw = ph * 4 // 3; px, py = 170 * S, 110 * S; cs = pw / GW
im.paste(Image.open("painting/les-final.jpg").convert("RGB").resize((pw, ph), Image.LANCZOS), (px, py))
ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
for i in range(GW + 1): od.line([(px + i * cs, py), (px + i * cs, py + ph)], fill=BG + (235,), width=3 * S)
for j in range(GH + 1): od.line([(px, py + j * cs), (px + pw, py + j * cs)], fill=BG + (235,), width=3 * S)
im = Image.alpha_composite(im.convert("RGBA"), ov)
sx0, sy0 = px + fx * cs, py + fy * cs; cx, cw = 1360 * S, 74 * S
ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
od.polygon([(sx0 + cs, sy0), (cx, py), (cx, py + ph), (sx0 + cs, sy0 + cs)], fill=FOX + (95,))
od.line([(sx0 + cs, sy0), (cx, py)], fill=FOX + (255,), width=2 * S); od.line([(sx0 + cs, sy0 + cs), (cx, py + ph)], fill=FOX + (255,), width=2 * S)
im = Image.alpha_composite(im, ov).convert("RGB"); d = ImageDraw.Draw(im)
d.rectangle([sx0 - 5 * S, sy0 - 5 * S, sx0 + cs + 5 * S, sy0 + cs + 5 * S], outline=BG, width=3 * S)
d.rectangle([sx0 - 2 * S, sy0 - 2 * S, sx0 + cs + 2 * S, sy0 + cs + 2 * S], outline=FOX, width=6 * S)
vals = (np.tanh(np.random.default_rng(7).standard_normal(3072) * 0.8) + 1) / 2
im.paste(Image.fromarray((LPCM(vals)[:, :3] * 255).astype(np.uint8)[:, None, :]).resize((cw, ph), Image.BOX), (cx, py)); d.rectangle([cx, py, cx + cw, py + ph], outline=INK, width=S)
tx = cx + cw + 30 * S
d.text((tx, py - 6 * S), "one square", font=F(52), fill=FOX); d.text((tx, py + 62 * S), "= 3,072 numbers", font=F(44), fill=INK)
d.text((tx, py + ph - 44 * S), "(drawn, not real)", font=F(30, "Italic"), fill=MUT)
d.text((W // 2, py + ph + 44 * S), "Fig. 0.  My painting, the way a video model holds it: 300 squares of numbers.", font=F(38, "Italic"), fill=MUT, anchor="ma")
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/cover-squares.jpg", quality=93); print("cover-squares ok")
