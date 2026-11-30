import cv2, numpy as np, sys, json
def orange_mass(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
    w = np.exp(-((h - 8) / 5) ** 2) * np.clip((s - 0.35) / 0.4, 0, 1) * np.clip((v - 0.3) / 0.3, 0, 1)
    return w
res = {}
for name in sys.argv[1:]:
    c = cv2.VideoCapture(name); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        f = f[330:630, 200:900]                    # animals strip (1024x768 frame)
        w = orange_mass(f); m = w.sum()
        yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        cx, cy = (w * xx).sum() / m, (w * yy).sum() / m
        var = (w * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / m
        peak = np.percentile(w[w > 0.05], 90) if (w > 0.05).sum() > 50 else 0
        out.append((float(m), float(cx), float(cy), float(var), float(peak)))
    res[name] = out
    o = np.array(out); t = np.arange(len(o))
    print(name, " mass f0/60/120: %.0f %.0f %.0f" % (o[0, 0], o[60, 0], o[120, 0]),
          " sigma f0/30/60/90/120:", " ".join("%.0f" % np.sqrt(o[i, 3]) for i in (0, 30, 60, 90, 120)),
          " peak f0/60/120: %.2f %.2f %.2f" % (o[0, 4], o[60, 4], o[120, 4]))
    # fit var = a + b*t^p on frames 1..120
    lt, lv = np.log(t[4:]), np.log(np.maximum(o[4:, 3] - o[0, 3], 1))
    p = np.polyfit(lt, lv, 1)[0]
    print("    excess variance ~ t^%.2f" % p)
json.dump(res, open("spread.json", "w"))
