# Moving versions: the word "animals" travelling through the 30 layers; four animal names travelling through the layers.
import torch, numpy as np, cv2, matplotlib
from PIL import Image, ImageDraw, ImageFont
GH, GW = 15, 20
BG, INK, MUT, FOX = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46)
from matplotlib.colors import LinearSegmentedColormap
LPCM = LinearSegmentedColormap.from_list("lp", ["#1d2a44", "#34466f", "#7a4f6e", "#c9633a", "#e8a53d", "#fbe8a6"])
cm = LPCM
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"painting/masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) for c in C}
ANY = np.clip(sum(FR.values()), 0, 1); animal = ANY >= 0.4; forest = ANY < 0.02; fox = FR["oranzove"] >= 0.4
A = torch.load("steer/zoo/out/xattn-animals.pt").numpy(); W = {k: v.numpy() for k, v in torch.load("steer/zoo/out/xattn-words.pt").items()}
F = lambda s, z: ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSerif-" + ("Bold" if "b" in z else "Italic" if "i" in z else "Regular") + ".ttf", s)
def auc(s, pos, neg):
    p, n = s[pos], s[neg]; return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())
def tile(s, w, h, outline=None, own=None, extra=None):
    base = cv2.cvtColor(cv2.resize(cv2.imread("painting/les-final.jpg"), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    g = (s - s.min()) / (s.max() - s.min() + 1e-9); col = (cm(cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST))[..., :3] * 255)
    im = (base * 0.55 + 0.45 * 255) * 0.25 + col * 0.75
    im = Image.fromarray(im.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im); cx, cy = w / GW, h / GH
    for m, c in [(extra, (246, 239, 223)), (outline, FOX), (own, (120, 170, 230))]:
        if m is None: continue
        for y, x in zip(*np.where(m)):
            for dy, dx, seg in [(-1, 0, [(x, y), (x + 1, y)]), (1, 0, [(x, y + 1), (x + 1, y + 1)]), (0, -1, [(x, y), (x, y + 1)]), (0, 1, [(x + 1, y), (x + 1, y + 1)])]:
                yy, xx = y + dy, x + dx
                if not (0 <= yy < GH and 0 <= xx < GW and m[yy, xx]): d.line([(seg[0][0] * cx, seg[0][1] * cy), (seg[1][0] * cx, seg[1][1] * cy)], fill=c, width=4)
    return im
def strip(b, w):                                     # layer ruler with the middle marked
    im = Image.new("RGB", (w, 34), BG); d = ImageDraw.Draw(im); x0, x1 = 20, w - 20; step = (x1 - x0) / 29
    d.rectangle([x0 + 7 * step - 6, 6, x0 + 15 * step + 6, 26], fill=(240, 222, 196))
    for i in range(30):
        x = x0 + i * step; d.ellipse([x - 4, 12, x + 4, 20], fill=FOX if i == b else (205, 194, 172))
    return im
def interp(maps, sub=8, hold=3):                     # slow, eased glide between layers
    out = []
    for b in range(30):
        nxt = maps[min(b + 1, 29)]
        out += [(b, maps[b])] * hold
        for k in range(sub if b < 29 else 0):
            t = 0.5 - 0.5 * np.cos(np.pi * k / sub); out.append((b if t < 0.5 else b + 1, (1 - t) * maps[b] + t * nxt))
    return out + [(29, maps[29])] * 20
import os, subprocess, shutil
def save(frames, name, gw):
    d = f"/tmp/claude-1000/s/344928457766/scratchpad/{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for i, f in enumerate(frames): f.save(f"{d}/{i:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{d}/%04d.png", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", f"docs/steer/{name}.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{d}/%04d.png", "-vf", f"fps=8,scale={gw}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=5", f"docs/steer/{name}.gif"], check=True)
def tags(d, x, y, tw, items, size=19):            # name tags next to the outlined animals: (name, mask key, colour, side)
    for name, mk, col, side in items:
        ys, xs = np.where(FR[mk] >= 0.4); cs = tw / GW; f = F(size, "b"); wd = d.textlength(name, font=f); hh = size + 7
        tx, ty = (x + (xs.max() + 1) * cs + 8, y + (ys.min() + ys.max() + 1) / 2 * cs - hh / 2) if side == "r" else (x + (xs.min() + xs.max() + 1) / 2 * cs - wd / 2, y + (ys.max() + 1) * cs + 6)
        tx = max(x + 8, min(tx, x + tw - wd - 8))
        d.rounded_rectangle([tx - 6, ty - 1, tx + wd + 6, ty + hh], radius=5, fill=BG); d.text((tx, ty), name, font=f, fill=col)
# --- film 1: "animals" through 30 layers
w, h = 640, 480; frames = []
for b, s in interp([A[i] for i in range(30)]):
    im = Image.new("RGB", (w, h + 110), BG); d = ImageDraw.Draw(im)
    d.text((20, 14), "Fig. 8.  Where the model looks for “animals”", font=F(22, ""), fill=INK)
    a = auc(A[b], animal, forest)
    d.text((20, 46), f"layer {b:2d}", font=F(19, ""), fill=FOX if 7 <= b <= 15 else MUT); d.text((150, 46), f"finds the animals: {a:.2f}", font=F(19, ""), fill=INK if a > 0.9 else MUT)
    im.paste(strip(b, w), (0, 72)); im.paste(tile(s, w, h, outline=fox, extra=animal & ~fox), (0, 108))
    tags(d, 0, 108, w, [("fox", "oranzove", FOX, "r"), ("wolf", "hnede", INK, "b"), ("bat", "nahore", INK, "b"), ("butterfly", "motyl", INK, "r"), ("lizard", "modre", INK, "b"), ("snake", "had", INK, "r")], 21); frames.append(im)
save(frames, "f2-film", 440)
# --- film 2: four names through the layers
ws = [("fox", "oranzove"), ("bat", "nahore"), ("butterfly", "motyl"), ("snake", "had")]; tw, th = 400, 300
seq = {k: interp([W[k][i] for i in range(30)]) for k, _ in ws}; frames = []
for n in range(len(seq["fox"])):
    b = seq["fox"][n][0]; im = Image.new("RGB", (2 * tw + 12, 2 * th + 190), BG); d = ImageDraw.Draw(im)
    d.text((16, 12), "Fig. 9.  Ask for an animal by name", font=F(22, ""), fill=INK)
    d.text((16, 44), f"layer {b:2d}", font=F(19, ""), fill=FOX if 7 <= b <= 15 else MUT)
    d.text((140, 46), "bright: where the model looks for the word", font=F(17, "i"), fill=MUT)
    im.paste(strip(b, 2 * tw + 12), (0, 72))
    for i, (k, own) in enumerate(ws):
        x, y = (i % 2) * (tw + 12), 140 + (i // 2) * (th + 22)
        d.text((x + 6, y - 26), f"“{k}”", font=F(18, "b"), fill=INK)
        im.paste(tile(seq[k][n][1], tw, th, outline=fox, own=None if k == "fox" else FR[own] >= 0.4, extra=FR["hnede"] >= 0.4), (x, y))
        tags(d, x, y, tw, [("fox", "oranzove", FOX, "r"), ("wolf", "hnede", INK, "b")] + ([] if k == "fox" else [(k, own, (52, 100, 170), "r" if k == "snake" else "b")]))
    frames.append(im)
save(frames, "f4-film", 480)
print("films ok")
