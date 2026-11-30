"""Slide figure: time of all 196 drafter projections for one token (results/ext/kernels/kernels2_t8.json,
called from Python, 8 threads, r7i.8xlarge). Same style as acceptance_slide.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [  # label, ms per token, kind
    ("BF16", 15.4, "base"),
    ("2-bit", 15.0, "base"),
    ("GLUT\nbefore", 12.8, "old"),
    ("+ new\nkernel", 8.6, "new"),
    ("+ integer\ntables", 6.1, "new"),
]
col = {"base": "#b8b8b8", "old": "#444444", "new": "#2a78d6"}
plt.rcParams.update({"font.family": "Arial", "font.size": 14.5})
fig, ax = plt.subplots(figsize=(7.0, 5.0))
x = range(len(rows))
ax.bar(x, [r[1] for r in rows], width=0.62, color=[col[r[2]] for r in rows])
for i, (lab, ms, k) in enumerate(rows):
    ax.text(i, ms + 0.25, f"{ms:.1f}", ha="center", va="bottom", fontsize=15,
            fontweight="bold" if k == "new" else "normal", color="#0b0b0b")
    ax.text(i, -0.205, f"{rows[0][1] / ms:.1f}×", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=13, color="#52514e")
ax.set_xticks(list(x))
ax.set_xticklabels([r[0] for r in rows], fontsize=13, linespacing=1.15, color="#0b0b0b")
ax.tick_params(axis="x", length=0, pad=6)
ax.set_yticks([])
ax.set_ylim(0, 17.5)
ax.set_xlim(-0.6, len(rows) - 0.4)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#888888")
ax.set_title("Drafter time per token, ms (CPU, lower is better)", fontsize=15.5, pad=8)
ax.text(0.5, -0.30, "Bottom row: speedup vs BF16", transform=ax.transAxes, fontsize=12, color="#52514e",
        ha="center", va="top")
fig.tight_layout()
fig.savefig("speed_slide.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
