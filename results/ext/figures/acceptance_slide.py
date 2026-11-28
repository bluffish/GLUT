"""Slide figure: acceptance on prepare.py's test set (16 sequences), README baselines plus the
two new GLUT rows (results/ext/scores.json, results/ext/train/tail14_p2_lr0.02)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [  # label, alpha, bytes vs BF16, kind
    ("2-bit\nRTN", 0.020, "0.14×", "base"),
    ("2-bit\nGPTQ", 0.066, "0.14×", "base"),
    ("GLUT\nbefore", 0.318, "0.14×", "old"),
    ("+ more\ncalibration", 0.450, "0.14×", "new"),
    ("+ trained\ntables", 0.502, "0.14×", "new"),
    ("3-bit\nGPTQ", 0.527, "0.20×", "base"),
    ("Exact\ndrafter", 0.650, "1×", "base"),
]
col = {"base": "#b8b8b8", "old": "#444444", "new": "#2a78d6"}
plt.rcParams.update({"font.family": "Arial", "font.size": 14.5})
fig, ax = plt.subplots(figsize=(7.0, 5.0))
x = range(len(rows))
ax.bar(x, [r[1] for r in rows], width=0.62, color=[col[r[3]] for r in rows])
for i, (lab, a, b, k) in enumerate(rows):
    ax.text(i, a + 0.012, f"{a:.3f}", ha="center", va="bottom",
            fontsize=15, fontweight="bold" if k == "new" else "normal", color="#0b0b0b")
ax.set_xticks(list(x))
ax.set_xticklabels([r[0] for r in rows], fontsize=13, linespacing=1.15)
for i, r in enumerate(rows):
    ax.text(i, -0.205, r[2], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=13, color="#52514e")
for t, r in zip(ax.get_xticklabels(), rows):
    t.set_color("#0b0b0b")
ax.tick_params(axis="x", length=0, pad=6)
ax.set_yticks([])
ax.set_ylim(0, 0.74)
ax.set_xlim(-0.6, len(rows) - 0.4)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#888888")
ax.set_title("Acceptance rate α (Qwen, held-out test)", fontsize=15.5, pad=8)
ax.text(0.5, -0.30, "Bottom row: bytes read per token vs BF16", transform=ax.transAxes,
        fontsize=12, color="#52514e", ha="center", va="top")
fig.tight_layout()
fig.savefig("acceptance_slide.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
