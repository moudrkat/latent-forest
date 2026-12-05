# The same faint paper grain on every still figure (as on the banner). Usage: python steer/zoo/paper.py file...
import sys, numpy as np, cv2
from PIL import Image
def grain(path, seed=3):
    a = np.asarray(Image.open(path).convert("RGB"), np.float32); h, w = a.shape[:2]
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 5, (h, w, 1)).astype(np.float32), (0, 0), 1.2)[..., None]
    Image.fromarray((a + n).clip(0, 255).astype(np.uint8)).save(path, quality=93)
if __name__ == "__main__":
    for p in sys.argv[1:]: grain(p); print("grain", p)
