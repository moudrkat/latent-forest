import sys, torch, numpy as np
from PIL import Image
from diffusers import WanImageToVideoPipeline, AutoencoderKLWan
from diffusers.utils import export_to_video

M = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
STYLE = ("A naive acrylic painting on canvas, painted by children, comes alive. Keep the painted style, the thick brush "
         "strokes, the canvas texture and the glued pompoms and sequins exactly as they are. ")
PROMPTS = {
 "svetlusky": STYLE + "Magic awakens in the enchanted forest: the colourful pompoms start to glow softly and float up from the "
   "grass like fireflies, drifting slowly between the tall blue tree trunks. The glitter on the ground twinkles and sparkles. "
   "Warm golden light rays shimmer through the trees from the sky. The sequin butterflies gently flap their shiny wings. "
   "The painted animals slowly turn their heads and look around in wonder. Dreamy, gentle, magical, slow motion.",
 "zvirata": STYLE + "The painted animals in the enchanted forest come to life: the brown animal and the orange animal step "
   "forward through the grass and sniff each other playfully, the little animals on the ground wake up and stretch. "
   "Tiny glowing sparkles swirl around them like fairy dust, sequin butterflies flutter up into the air, "
   "the pompoms glow like little lanterns. Soft breeze moves the grass. Whimsical storybook magic, static camera.",
 "vsichni": STYLE + "Static camera. All the painted creatures of the enchanted forest come alive at once: the big green and blue "
   "butterfly on the left flaps its wings and flutters up a little, the small blue creature with the red top on the left hops "
   "and wiggles, the long dark snake lying in the grass at the bottom slowly slithers and curls, the orange animal turns its "
   "head and walks a few steps, the brown animal nods and wags, the brown winged creature high on the tree at the top right flaps its wings, the red creature in the grass next to the snake wiggles. The small shiny sequin butterflies flap their wings. "
   "The colourful pompoms stay in their places and softly pulse and glow. Whimsical storybook magic, gentle motion.",
 "kamera": STYLE + "Slow dreamy camera push-in into the enchanted forest, between the painted tree trunks towards the glowing "
   "golden light. Hundreds of tiny magical sparkles and glowing pompom lights float in the air like fireflies, the glitter "
   "shimmers, sequin butterflies fly past the camera, the painted animals blink and move gently. Fairy tale atmosphere.",
}
NEG = ("photorealistic, 3d render, realistic animals, new objects, text, watermark, blurry, distorted, deformed, "
       "static image, frozen, low quality, jpeg artifacts, ugly faces")

name, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 42
vae = AutoencoderKLWan.from_pretrained(M, subfolder="vae", torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(M, vae=vae, torch_dtype=torch.bfloat16)
pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
try: pipe.vae.enable_tiling()
except Exception as e: print("no tiling", e)

img = Image.open("les-final.jpg").convert("RGB").resize((1280, 960), Image.LANCZOS)
# 1280x960 is too big for 16 GB at 121 frames; use 960x720-ish multiples of 32
W, H = 1024, 768
img = img.resize((W, H), Image.LANCZOS)
out = pipe(image=img, prompt=PROMPTS[name], negative_prompt=NEG, height=H, width=W,
           num_frames=121, guidance_scale=5.0, num_inference_steps=40,
           generator=torch.Generator("cuda").manual_seed(seed)).frames[0]
export_to_video(out, f"les-{name}-{seed}.mp4", fps=24)
print("SAVED", name, seed, flush=True)
