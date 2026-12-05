# The equations, for the grown-ups who cannot refuse one.
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG, INK, MUT, FOX = "#f6efdf", "#24324a", "#7d7466", "#d8692e"
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["text.color"] = INK
fig = plt.figure(figsize=(10, 5.6), facecolor=BG); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
rows = [
    (r"$a_{ij}^{(\ell)} \;=\; \mathrm{softmax}_j\!\left(\frac{q_i^{(\ell)}\cdot k_j^{(\ell)}}{\sqrt{d}}\right)$", "how much square $i$\nasks word $j$ in layer $\\ell$"),
    (r"$m_i^{(\ell)}(w) \;=\; \langle\, a_{i,w}^{(\ell)} \,\rangle_{\mathrm{heads,\ steps,\ frames,\ noises}}$", "the map of word $w$"),
    (r"$\mathrm{AUC}^{(\ell)} \;=\; P(\, m_{\mathrm{animal}}^{(\ell)} > m_{\mathrm{forest}}^{(\ell)} \,)$", "$\\mathrm{AUC}^{(13)} = 0.998$"),
    (r"$s^{(\ell)}(w) \;=\; \frac{\sum_{i\,\in\,\mathrm{fox}} m_i^{(\ell)}(w)}{\sum_{i} m_i^{(\ell)}(w)}$", "$s^{(10)}(\\mathrm{bat}) = 11\\% \;>\; s^{(10)}(\\mathrm{fox}) = 8\\%$"),
]
fig.text(0.05, 0.92, "Fig. 11.  For the grown-ups who cannot resist an equation", fontsize=16, color=INK, family="Noto Serif")
for n, (eq, note) in enumerate(rows):
    y = 0.74 - n * 0.19
    fig.text(0.07, y, eq, fontsize=21, color=INK, va="center")
    fig.text(0.66, y, note, fontsize=13.5, color=FOX if n >= 2 else MUT, family="Noto Serif", style="italic", va="center")
fig.savefig("docs/steer/eq.png", dpi=160, facecolor=BG); print("eq ok")
