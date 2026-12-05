# Fig. 1 (the painting) and Fig. 3 (the painting moves): the same paper and title strip as the other figures, so every figure carries its number.
import os, glob, shutil, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
BG, INK = (246, 239, 223), (36, 50, 74)
F = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", int(s))
# --- Fig. 1: the painting
W, pw = 1600, 1480; ph = pw * 3 // 4; top = 130
im = Image.new("RGB", (W, top + ph + 60), BG); d = ImageDraw.Draw(im)
d.text((44, 30), "Fig. 1.  The painting", font=F(54), fill=INK)
im.paste(Image.open("painting/les-final.jpg").convert("RGB").resize((pw, ph), Image.LANCZOS), ((W - pw) // 2, top))
im.save("docs/steer/f-painting.jpg", quality=90); print("painting ok")
# --- Fig. 3: the painting moves (GIF with a title strip)
tmp = sys.argv[1] if len(sys.argv) > 1 else "/tmp/f0"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp + "/in"); os.makedirs(tmp + "/out")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "docs/steer/f0-alive.mp4", "-vf", "fps=12,scale=480:-1:flags=lanczos", tmp + "/in/%04d.png"], check=True)
for k, p in enumerate(sorted(glob.glob(tmp + "/in/*.png"))):
    fr = Image.open(p).convert("RGB"); c = Image.new("RGB", (fr.width, fr.height + 44), BG); ImageDraw.Draw(c).text((14, 8), "Fig. 3.  The painting moves", font=F(20), fill=INK)
    c.paste(fr, (0, 44)); c.save(f"{tmp}/out/{k:04d}.png")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", tmp + "/out/%04d.png", "-vf", "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "docs/steer/f0-alive.gif"], check=True)
shutil.copy("docs/steer/f0-alive.gif", "docs/steer/linkedin/f0-alive.gif"); print("alive ok", os.path.getsize("docs/steer/f0-alive.gif") // 1024, "KB")
