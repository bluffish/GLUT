"""Slide figures for the C decode loop and larger targets (results/ext/e2e_c/*.jsonl, 8 threads, r7i.8xlarge).
Blue marks a positive result (faster than the target alone); grey marks the rest. Same style as speed_slide.py.
  e2e_speedup_slide.png  end-to-end speedup of each drafter against Qwen3-1.7B in the C loop
  loop_slide.png         ms per token in the PyTorch loop and in the C loop
  targets_slide.png      speedup against 1.7B, 4B and 8B targets"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREY, DARK, INK, MUTED = "#2a78d6", "#b8b8b8", "#444444", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "Arial", "font.size": 14.5})


def clean(ax, keep_left=False):
    for s in ("top", "right") + (() if keep_left else ("left",)):
        ax.spines[s].set_visible(False)


# ---- 1. speedup of each drafter, C loop, 1.7B target, draft length 1
rows = [  # label, ms per token
    ("GLUT\nbefore", 52.67), ("+ new\nkernel", 48.45), ("+ integer\ntables", 46.54), ("+ lookup\nhead", 44.88),
    ("+ trained\ntables", 43.71), ("Exact", 42.38), ("Exact +\nlookup head", 41.12),
]
T = 46.0
fig, ax = plt.subplots(figsize=(7.0, 5.0))
for i, (lab, ms) in enumerate(rows):
    s = T / ms
    pos = s > 1
    ax.bar(i, s - 1, width=0.64, color=BLUE if pos else GREY)
    ax.text(i, s - 1 + (0.006 if pos else -0.006), f"{s:.2f}×", ha="center", va="bottom" if pos else "top",
            fontsize=15, fontweight="bold" if pos else "normal", color=INK)
ax.axhline(0, color="#666666", lw=1.2)
ax.text(len(rows) - 0.45, -0.008, "target alone = 1×", ha="right", va="top", fontsize=12.5, color=MUTED)
ax.axvline(4.5, color="#cccccc", lw=1, ls=(0, (3, 3)))
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r[0] for r in rows], fontsize=12.5, linespacing=1.15, color=INK)
ax.tick_params(axis="x", length=0, pad=8)
ax.xaxis.set_ticks_position("bottom")
ax.spines["bottom"].set_position(("outward", 4))
ax.spines["bottom"].set_visible(False)
ax.set_yticks([])
ax.set_ylim(-0.175, 0.165)
ax.set_xlim(-0.6, len(rows) - 0.4)
clean(ax)
ax.set_title("End-to-end speedup with the decode loop in C\n(0.6B drafter, 1.7B target, CPU; higher is better)", fontsize=15.5, pad=8)
fig.tight_layout()
fig.savefig("e2e_speedup_slide.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---- 2. PyTorch loop against C loop, ms per token
groups = [("PyTorch loop", [80.7, 86.0, 88.5], ["80.7", "86.0", "86–91"]), ("C loop", [46.0, 41.12, 43.71], ["46.0", "41.1", "43.7"])]
names = ["Target\nalone", "Exact +\nlookup head", "GLUT, all 3\nchanges"]
fig, ax = plt.subplots(figsize=(7.0, 5.0))
xt, xl = [], []
for g, (gname, vals, labs) in enumerate(groups):
    for j, (v, lab) in enumerate(zip(vals, labs)):
        x = g * 4.1 + j * 1.12
        pos = j > 0 and v < vals[0]
        ax.bar(x, v, width=0.78, color=DARK if j == 0 else (BLUE if pos else GREY))
        ax.text(x, v + 1.2, lab, ha="center", va="bottom", fontsize=15, fontweight="bold" if pos else "normal", color=INK)
        if j > 0:
            ax.text(x, -0.215, f"{vals[0] / v:.2f}×", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=13, fontweight="bold" if pos else "normal", color=BLUE if pos else MUTED)
        xt.append(x); xl.append(names[j])
    ax.text(g * 4.1 + 1.12, 100, gname, ha="center", va="bottom", fontsize=15, color=INK)
ax.set_xticks(xt)
ax.set_xticklabels(xl, fontsize=11.5, linespacing=1.15, color=INK)
ax.tick_params(axis="x", length=0, pad=6)
ax.set_yticks([])
ax.set_ylim(0, 108)
clean(ax)
ax.spines["bottom"].set_color("#888888")
ax.set_title("Time per generated token, ms (1.7B target, CPU, lower is better)", fontsize=15.5, pad=8)
ax.text(0.5, -0.31, "Bottom row: speedup over the target alone in the same loop", transform=ax.transAxes, fontsize=12,
        color=MUTED, ha="center", va="top")
fig.tight_layout()
fig.savefig("loop_slide.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

# ---- 3. speedup against larger targets
xs = [0, 1, 2]
exact = [46.0 / 41.12, 110.10 / 89.13, 202.60 / 159.08]
glut = [46.0 / 43.71, 110.10 / 97.11, 202.60 / 176.23]
fig, ax = plt.subplots(figsize=(7.0, 5.0))
ax.axhline(1, color="#666666", lw=1.2, ls=(0, (4, 3)))
ax.text(3.05, 1.004, "target alone = 1×", ha="right", va="bottom", fontsize=12.5, color=MUTED)
ax.plot(xs, exact, "-o", color=DARK, lw=2.2, ms=7)
ax.plot(xs, glut, "-o", color=BLUE, lw=2.8, ms=8)
for x, v in zip(xs, exact):
    ax.text(x, v + 0.012, f"{v:.2f}×", ha="center", va="bottom", fontsize=14, color=INK)
for x, v in zip(xs, glut):
    ax.text(x, v - 0.014, f"{v:.2f}×", ha="center", va="top", fontsize=15, fontweight="bold", color=BLUE)
ax.text(2.22, exact[2], "Exact +\nlookup head", ha="left", va="center", fontsize=13, color=DARK, linespacing=1.1)
ax.text(2.22, glut[2], "GLUT, all\nthree changes", ha="left", va="center", fontsize=13, color=BLUE, fontweight="bold", linespacing=1.1)
ax.set_xticks(xs)
ax.set_xticklabels(["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"], fontsize=14, color=INK)
ax.set_xlabel("Target model (drafter is Qwen3-0.6B)", fontsize=13.5, color=MUTED, labelpad=8)
ax.tick_params(axis="x", length=0, pad=8)
ax.set_yticks([])
ax.set_ylim(0.955, 1.33)
ax.set_xlim(-0.3, 3.1)
clean(ax)
ax.spines["bottom"].set_color("#888888")
ax.set_title("End-to-end speedup grows with the target (C loop, CPU)", fontsize=15.5, pad=8)
fig.tight_layout()
fig.savefig("targets_slide.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
