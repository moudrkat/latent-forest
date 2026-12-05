# Fig 8 on paper: share of each word's attention landing on the fox (left) and on the wolf beside her (right).
import torch, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
GH, GW = 15, 20
PAPER, INK, MUT, FOX, PLUM, BLUE = "#f6efdf", "#24324a", "#7d7466", "#d8692e", "#7a4f6e", "#34466f"
plt.rcParams.update({"font.family": "Noto Serif", "text.color": INK})
C = ["nahore", "motyl", "oranzove", "hnede", "modre", "had", "cervene"]
FR = {c: cv2.resize(cv2.imread(f"painting/masks/mask2-{c}.png", 0).astype(np.float32) / 255, (GW, GH), interpolation=cv2.INTER_AREA) >= 0.4 for c in C}
W = {k: v.numpy() for k, v in torch.load("steer/zoo/out/xattn-words.pt").items()}
col = {"bat": PLUM, "fox": FOX, "sky": BLUE}
fig, axs = plt.subplots(1, 2, figsize=(10, 5.6), facecolor=PAPER, sharey=True)
fig.subplots_adjust(left=0.10, right=0.98, top=0.74, bottom=0.14, wspace=0.08)
out = {}
for ax, (m, name) in zip(axs, [("oranzove", "on the fox"), ("hnede", "on the wolf beside her")]):
    mask = FR[m]; area = 100 * mask.sum() / mask.size
    sh = {w: np.array([100 * W[w][b][mask].sum() / W[w][b].sum() for b in range(30)]) for w in ["fox", "bat", "sky"]}
    ax.set_facecolor(PAPER); ax.set_xlim(-0.6, 29.6); ax.set_ylim(0, 15)
    ax.axvspan(6.5, 15.5, color="#ece2cb", zorder=0.5)
    ax.axhline(area, color=MUT, lw=1.2, ls=(0, (2, 4)), zorder=1)
    for w in ["sky", "fox", "bat"]:
        ax.plot(range(30), sh[w], color=col[w], lw=3, alpha=0.95, solid_capstyle="round", zorder=3)
    for w, dy in [("bat", 0.5), ("fox", -0.5)]:
        b = int(np.argmax(sh[w])); ax.scatter([b], [sh[w][b]], s=70, color=col[w], zorder=4, lw=0)
    ax.text(0, 14.0, name, fontsize=18, color=INK)
    ax.set_xticks([0, 10, 20, 29]); ax.tick_params(colors=MUT, labelsize=15, length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel("layer", color=MUT, fontsize=15, style="italic")
    out[m] = {w: round(float(sh[w].max()), 1) for w in sh}; out[m]["size"] = round(area, 1)
axs[0].set_ylabel("share of the word’s attention", color=MUT, fontsize=14, style="italic"); axs[0].set_yticks([0, 5, 10, 15]); axs[0].set_yticklabels(["0 %", "5 %", "10 %", "15 %"])
axs[0].text(18, 3.0, "dashed:\nthe animal’s share", fontsize=14, color=MUT, style="italic")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=col[w], lw=3) for w in ["fox", "bat", "sky"]], ["“fox”", "“bat”", "“sky”"], loc="upper right", bbox_to_anchor=(0.98, 0.86), ncol=3, frameon=False, fontsize=16)
fig.text(0.03, 0.91, "Fig. 10.  Where the model looks for each word", fontsize=23, color=INK)
fig.text(0.03, 0.845, "Ask for the fox or the bat: the model looks at the fox and the wolf.", fontsize=15, color=MUT, style="italic")
fig.savefig("docs/steer/f5-fox-share.png", dpi=160, facecolor=PAPER); plt.close(fig)
print(out)
