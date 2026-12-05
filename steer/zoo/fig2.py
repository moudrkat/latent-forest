# Fig 2 (GIF): three foxes from one painting, relabelled big for LinkedIn. Source: geometry/three-foxes.mp4 (panels 520x460 at x=80,636,1192, y=113).
import subprocess, os, shutil, glob
from PIL import Image, ImageDraw, ImageFont
BG, INK, MUT, FOX = (246, 239, 223), (36, 50, 74), (125, 116, 102), (216, 105, 46)
F = lambda s, st="Regular": ImageFont.truetype(f"/usr/share/fonts/truetype/noto/NotoSerif-{st}.ttf", s)
tmp = "/tmp/claude-1000/s/344928457766/scratchpad/fig2"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp + "/src"); os.makedirs(tmp + "/out")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "geometry/three-foxes.mp4", "-vf", "fps=6", f"{tmp}/src/%04d.png"], check=True)
src = sorted(glob.glob(f"{tmp}/src/*.png")); n = len(src)
W, H = 1200, 560; pw, ph = 372, 329; gap = 22; x0 = (W - 3 * pw - 2 * gap) // 2; y0 = 110
labels = ["resized directly", "resized via 800×600", "shifted by one pixel"]
for i, p in enumerate(src + [src[-1]] * 10):
    s = Image.open(p).convert("RGB"); im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((x0, 18), "Fig. 2 — one painting, three foxes", font=F(40), fill=INK)
    d.text((x0 + 2, 70), "The same painting, changed too little to see. The model’s guess, step by step.", font=F(22, "Italic"), fill=MUT)
    for k, sx in enumerate((80, 636, 1192)):
        x = x0 + k * (pw + gap); im.paste(s.crop((sx, 113, sx + 520, 573)).resize((pw, ph), Image.LANCZOS), (x, y0)); d.rectangle([x, y0, x + pw - 1, y0 + ph - 1], outline=INK, width=1)
        d.text((x + pw / 2, y0 + ph + 14), labels[k], font=F(30, "Italic"), fill=FOX if i >= n - 1 else INK, anchor="ma")
    im.save(f"{tmp}/out/{i:04d}.png")
for out, wd in [("docs/steer/three-foxes-big.gif", 760)]:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "6", "-i", f"{tmp}/out/%04d.png", "-vf", f"scale={wd}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", out], check=True)
    print(out, os.path.getsize(out) // 1024, "KB", n, "frames")
