# Fig 3a (GIF): noise -> 40 steps -> video, the model's real guesses (docs/sprites/ref-XX.jpg).
# Fig 3b (PNG): inside one step: 30 layers, every layer may ask the words. Neutral: no results here.
import numpy as np, os, subprocess, shutil
from PIL import Image, ImageDraw, ImageFont
BG, INK, MUT, FOX, LINE = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46), (205, 194, 172)
GOLD = (232, 165, 61)
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", s)
STEPS = [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32, 36, 40]
w, h = 560, 420
def guess(s): return Image.open(f"docs/sprites/ref-{s:02d}.jpg").convert("RGB").crop((5 * 344, 0, 6 * 344, 304)).resize((w, h), Image.LANCZOS)
rng = np.random.default_rng(0)
noise = Image.fromarray((np.clip(rng.normal(0.5, 0.28, (76, 86, 3)), 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)
keys = [(0, noise)] + [(s, guess(s)) for s in STEPS]
def frame(img, s):
    W, H = 640, h + 190; im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((24, 16), "Fig. 3a — from noise to a video, in 40 steps", font=F(27), fill=INK)
    d.text((26, 58), "Each picture: the model’s guess so far.", font=F(19, "Italic"), fill=MUT)
    im.paste(img, (40, 100)); d.rectangle([40, 100, 40 + w, 100 + h], outline=INK, width=1)
    y = 100 + h + 34; x0, x1 = 40, 40 + w
    d.line([(x0, y), (x1, y)], fill=LINE, width=3); xs = x0 + (x1 - x0) * s / 40
    d.line([(x0, y), (xs, y)], fill=FOX, width=3); d.ellipse([xs - 7, y - 7, xs + 7, y + 7], fill=FOX)
    d.text((x0, y + 16), "noise" if s == 0 else f"step {s:.0f} of 40", font=F(22), fill=FOX if s else MUT)
    d.text((x1 - 70, y + 16), "video", font=F(22, "Italic"), fill=MUT)
    return im
frames = []
for (s0, a), (s1, b) in zip(keys[:-1], keys[1:]):
    n = 8 if s0 == 0 else 3
    for k in range(n):
        t = k / n; t = t * t * (3 - 2 * t)
        frames.append(frame(Image.blend(a, b, t), s0 + (s1 - s0) * t))
frames = [frame(noise, 0)] * 6 + frames + [frame(keys[-1][1], 40)] * 12
tmp = "/tmp/claude-1000/s/344928457766/scratchpad/f3a"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for i, f in enumerate(frames): f.save(f"{tmp}/{i:04d}.png")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8", "-i", f"{tmp}/%04d.png", "-vf", "split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", "docs/steer/f3a-steps.gif"], check=True)
shutil.copy("docs/steer/f3a-steps.gif", "docs/steer/linkedin/f3a-steps.gif")
print("3a", len(frames), os.path.getsize("docs/steer/f3a-steps.gif") // 1000, "KB")

# ---------- 3b
S = 2; W, H = 1600 * S, 860 * S
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); f = lambda s, st="Regular": F(int(s * S), st)
d.text((44 * S, 30 * S), "Fig. 3b — inside one step", font=f(54), fill=INK)
d.text((46 * S, 106 * S), "The picture passes through 30 layers. In every layer, it asks the words.", font=f(30, "Italic"), fill=MUT)
words = ["The", "painted", "animals", "in", "an", "enchanted", "forest."]
wf = f(40); ws = [d.textlength(x + " ", font=wf) for x in words]; x = (W - sum(ws)) / 2; wy = 210 * S; wc = []
for t, l in zip(words, ws):
    d.text((x, wy), t, font=wf, fill=INK); wc.append(x + (l - d.textlength(" ", font=wf)) / 2); x += l
d.text((W / 2, wy - 8 * S), "the prompt", font=f(24, "Italic"), fill=MUT, anchor="md")
paint = Image.open("painting/les-final.jpg").convert("RGB").resize((60 * S, 300 * S))
lx0, lx1, ly0, ly1 = 300 * S, 1300 * S, 440 * S, 720 * S; n = 30; step = (lx1 - lx0) / n; lw = step * 0.62
by = 330 * S
d.line([(W / 2, wy + 56 * S), (W / 2, by)], fill=FOX, width=2 * S)
d.line([(lx0 + lw / 2, by), (lx0 + (n - 1) * step + lw / 2, by)], fill=FOX, width=2 * S)
for b in range(n):
    x = lx0 + b * step + lw / 2; d.line([(x, by), (x, ly0 - 4 * S)], fill=FOX, width=S + 1)
d.text((W / 2 + 14 * S, by - 52 * S), "every layer asks every word", font=f(26, "Italic"), fill=FOX)
for b in range(n):
    x = lx0 + b * step; tile = Image.new("RGB", (int(lw), ly1 - ly0), tuple(int(0.55 * g + 0.45 * c) for g, c in zip(GOLD, BG)))
    im.paste(tile, (int(x), ly0)); d.rectangle([x, ly0, x + lw, ly1], outline=INK, width=S)
    if b in (0, 29): d.text((x + lw / 2, ly1 + 16 * S), str(b), font=f(28), fill=MUT, anchor="ma")
d.text((W / 2, ly1 + 16 * S), "30 layers", font=f(30, "Italic"), fill=MUT, anchor="ma")
d.text((48 * S, (ly0 + ly1) / 2 - 40 * S), "the picture", font=f(32), fill=INK); d.text((48 * S, (ly0 + ly1) / 2 + 2 * S), "+ noise", font=f(32), fill=INK)
d.text((1368 * S, (ly0 + ly1) / 2 - 40 * S), "a little", font=f(32), fill=INK); d.text((1368 * S, (ly0 + ly1) / 2 + 2 * S), "less noise", font=f(32), fill=INK)
for (a, b) in [(240 * S, 284 * S), (1312 * S, 1350 * S)]:
    y = (ly0 + ly1) / 2; d.line([(a, y), (b, y)], fill=INK, width=2 * S); d.polygon([(b, y - 7 * S), (b + 10 * S, y), (b, y + 7 * S)], fill=INK)
d.text((W / 2, 820 * S), "This happens at every step.", font=f(28, "Italic"), fill=MUT, anchor="md")
im.resize((W // S, H // S), Image.LANCZOS).save("docs/steer/f3b-layers.png"); print("3b ok")
