"""Slide figures 2-5, same style as acceptance_slide.py and speed_slide.py.
Sources: EXTENSIONS.md section 4 (tradeoff), results/ext/train_logs/g_last*.log (ladder),
results/ext/head/results.json and kernels/kernels2_head.json (head), results/ext/e2e/e2e.jsonl (draft step)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GREY, DARK, BLUE, RED, INK, INK2 = "#b8b8b8", "#444444", "#2a78d6", "#e34948", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "Arial", "font.size": 14.5})


def clean(ax, keep=("bottom",)):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
        ax.spines[s].set_color("#888888")


def save(fig, name):
    fig.savefig(name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ---------------------------------------------------------------- 2. acceptance vs draft cost
TARGET_MS = 54.9
def speedup(t, a):
    return max((1 - a ** (g + 1)) / ((1 - a) * (g * t / TARGET_MS + 1)) for g in range(1, 9))

fig, ax = plt.subplots(figsize=(7.0, 5.0))
T, A = np.meshgrid(np.linspace(2, 24, 200), np.linspace(0.30, 0.70, 200))
S = np.vectorize(speedup)(T, A)
cs = ax.contour(T, A, S, levels=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5], colors="#cfcfcf", linewidths=1.2)
ax.clabel(cs, fmt=lambda v: f"{v:.1f}×", fontsize=11.5, colors=INK2, inline_spacing=4,
          manual=[(18.6, 0.325), (12.2, 0.335), (7.2, 0.345), (4.2, 0.355), (3.3, 0.405), (3.3, 0.455)])
pts = [  # label, ms per draft token, acceptance (128 held-out sequences), colour, label offset, ha
    ("Exact", 19.8, 0.626, GREY, (0.5, 0.012), "left"),
    ("Exact +\nlookup head", 16.4, 0.625, GREY, (-0.5, 0.012), "right"),
    ("4-bit", 19.5, 0.535, GREY, (0.6, 0.0), "left"),
    ("GLUT before", 17.2, 0.386, DARK, (0.6, -0.006), "left"),
    ("GLUT now", 7.1, 0.428, BLUE, (0.0, 0.016), "center"),
]
ax.annotate("", xy=(7.7, 0.4255), xytext=(16.6, 0.3885),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2, mutation_scale=18))
for lab, t, a, c, (dx, dy), ha in pts:
    ax.scatter([t], [a], s=150, color=c, edgecolor="white", linewidth=2, zorder=3)
    ax.text(t + dx, a + dy, lab, ha=ha, va="bottom" if dy > 0 else "center", fontsize=13.5, color=INK,
            fontweight="bold" if c == BLUE else "normal", linespacing=1.1, zorder=4,
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))
ax.set_xlim(2, 24); ax.set_ylim(0.30, 0.70); ax.set_xticks([5, 10, 15, 20])
ax.set_xlabel("Draft time per token, ms (lower is faster)", fontsize=13.5, color=INK)
ax.set_ylabel("Acceptance rate α", fontsize=13.5, color=INK)
ax.tick_params(labelsize=12.5, colors=INK2, length=3)
clean(ax, keep=("bottom", "left"))
ax.set_title("Acceptance vs draft cost", fontsize=15.5, pad=8)
ax.text(0.5, -0.20, "Grey lines: projected speedup over the target alone", transform=ax.transAxes,
        fontsize=12, color=INK2, ha="center", va="top")
fig.tight_layout()
save(fig, "tradeoff_slide.png")

# ---------------------------------------------------------------- 3. depth ladder
n = [0, 1, 4, 8, 14, 20, 24, 28]
a = [0.393, 0.418, 0.422, 0.425, 0.425, 0.425, 0.425, 0.261]
fig, ax = plt.subplots(figsize=(7.0, 5.0))
ax.axhline(0.393, color="#9a9a9a", lw=1.3, ls=(0, (5, 4)), zorder=1)
ax.text(13, 0.388, "no training: 0.393", ha="center", va="top", fontsize=12.5, color=INK2)
ax.plot(n[:-1], a[:-1], color=BLUE, lw=2.4, marker="o", ms=9, mec="white", mew=1.8, zorder=3)
ax.plot(n[-2:], a[-2:], color=RED, lw=2.4, ls=(0, (2, 2)), zorder=2)
ax.plot(n[-1:], a[-1:], color=RED, marker="o", ms=10, mec="white", mew=1.8, zorder=3)
ax.text(1.7, 0.4125, "last layer only: 0.418", ha="left", va="top", fontsize=13, color=INK)
ax.text(14, 0.433, "last 8 to 24 layers: 0.425", ha="center", va="bottom", fontsize=13.5, color=INK, fontweight="bold")
ax.text(27.3, 0.262, "all 28 layers:\n0.261", ha="right", va="center", fontsize=13.5, color=INK, fontweight="bold",
        linespacing=1.1)
ax.set_xticks(n)
ax.set_xlim(-1, 29.2); ax.set_ylim(0.22, 0.46)
ax.set_yticks([0.25, 0.30, 0.35, 0.40, 0.45])
ax.tick_params(labelsize=12.5, colors=INK2, length=3)
ax.set_xlabel("Number of final layers whose tables are trained (of 28)", fontsize=13.5, color=INK)
ax.set_ylabel("Acceptance rate α", fontsize=13.5, color=INK)
clean(ax, keep=("bottom", "left"))
ax.set_title("Only the late layers can be trained", fontsize=15.5, pad=8)
fig.tight_layout()
save(fig, "ladder_slide.png")

# ---------------------------------------------------------------- 4. lookup output head diagram
fig, ax = plt.subplots(figsize=(9.6, 3.9))
ax.set_xlim(0, 96); ax.set_ylim(0, 39); ax.axis("off")
boxes = [  # x, width, title, body, new?
    (1, 16, "Hidden state", "1,024 dims", False),
    (23, 31, "Score all 151,936 tokens", "lookups + adds\non 4-bit codes\nreads 39 MB", True),
    (60, 13, "Keep top\n1,024", "", True),
    (79, 16, "Exact logits", "for those 1,024\nreads 2 MB", False),
]
y0, h = 13, 17
for x, w, title, body, new in boxes:
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2", lw=1.8,
                                fc="#dbe9fb" if new else "#efefef", ec=BLUE if new else "#8a8a8a"))
    if body:
        nb = body.count("\n") + 1
        top = y0 + h / 2 + (2.6 + 1.9 + 2.75 * nb) / 2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=13.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, top - 4.5, body, ha="center", va="top", fontsize=12.5, color=INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y0 + h / 2, title, ha="center", va="center", fontsize=13.5, fontweight="bold", color=INK,
                linespacing=1.2)
for (x, w, *_), (x2, *_) in zip(boxes[:-1], boxes[1:]):
    ax.annotate("", xy=(x2 - 0.8, y0 + h / 2), xytext=(x + w + 0.8, y0 + h / 2),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.8, mutation_scale=16))
ax.text(48, 37.5, "Lookup output head", ha="center", va="top", fontsize=15.5, color=INK)
ax.text(48, 8.2, "16-bit head: 311 MB and 4.38 ms per token     →     lookup head: 41 MB and 0.98 ms",
        ha="center", va="top", fontsize=13.5, color=INK)
ax.text(48, 3.6, "Costs 0.1 to 0.4 points of acceptance. The output distribution is unchanged.",
        ha="center", va="top", fontsize=12, color=INK2)
save(fig, "head_diagram_slide.png")

# ---------------------------------------------------------------- 5. where a draft step's time goes
labels = ["Exact\ndrafter", "GLUT\nbefore", "GLUT\nnow"]
total = [50.9, 41.0, 30.0]
FRAME = 18.6
fig, ax = plt.subplots(figsize=(7.0, 5.0))
x = np.arange(3)
ax.bar(x, [FRAME] * 3, width=0.55, color=DARK, label="Framework overhead (every projection stubbed out)")
ax.bar(x, [t - FRAME for t in total], bottom=[FRAME + 0.5] * 3, width=0.55, color=[GREY, GREY, BLUE],
       label="Projections and output head")
for i, t in enumerate(total):
    ax.text(i, FRAME / 2, f"{FRAME:.1f}", ha="center", va="center", fontsize=14, color="white")
    ax.text(i, FRAME + 0.5 + (t - FRAME) / 2, f"{t - FRAME:.1f}", ha="center", va="center", fontsize=14,
            color="white" if i == 2 else INK)
    ax.text(i, t + 1.3, f"{t:.0f} ms", ha="center", va="bottom", fontsize=15, color=INK,
            fontweight="bold" if i == 2 else "normal")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=13, color=INK, linespacing=1.15)
ax.tick_params(axis="x", length=0, pad=6)
ax.set_yticks([]); ax.set_ylim(0, 60); ax.set_xlim(-0.6, 2.6)
clean(ax)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREY, label="Projections and output head"),
                   Patch(color=DARK, label="Framework overhead (all projections stubbed out)")],
          loc="upper right", frameon=False, fontsize=12, handlelength=1.2, borderaxespad=0.1)
ax.set_title("One draft step in PyTorch, ms", fontsize=15.5, pad=8)
ax.text(0.5, -0.20, "For scale: one target token alone takes 80.7 ms", transform=ax.transAxes, fontsize=12,
        color=INK2, ha="center", va="top")
fig.tight_layout()
save(fig, "draft_step_slide.png")


# ---------------------------------------------------------------- 2b. acceptance vs draft cost, with 2-bit
# Same model and data as tradeoff_slide.png (EXTENSIONS.md section 4: kernel times at 8 threads, 128 held-out sequences,
# target Qwen3-1.7B at 54.9 ms per token). 2-bit: GPTQ g128, kernel 15.0 ms (kernels2_t8.json draft_q2_N1) + 16-bit head
# 4.38 ms = 19.4 ms; acceptance 0.066 is the README test set (16 sequences), not the 128-sequence set.
fig, ax = plt.subplots(figsize=(7.0, 6.2))
T, A = np.meshgrid(np.linspace(2, 24, 240), np.linspace(0.0, 0.70, 300))
S = np.vectorize(speedup)(T, A)
lv = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
cs = ax.contour(T, A, S, levels=lv, colors="#cfcfcf", linewidths=1.2)
man = []
for L in lv:                      # place each label where its line crosses x = 22 ms, else near the left edge
    col = S[:, np.argmin(abs(T[0] - 22))]
    a22 = np.interp(L, col, A[:, 0]) if col.min() < L < col.max() else None
    if L in (0.9, 1.0, 1.1):      # their right-edge spots sit on the 4-bit and GLUT-before labels
        col = S[:, np.argmin(abs(T[0] - 12))]; man.append((12, np.interp(L, col, A[:, 0])))
    elif a22 is not None and 0.02 < a22 < 0.68:
        man.append((22, a22))
    else:
        col = S[:, np.argmin(abs(T[0] - 3.3))]; man.append((3.3, np.interp(L, col, A[:, 0])))
ax.clabel(cs, fmt=lambda v: f"{v:.1f}×", fontsize=11.5, colors=INK2, inline_spacing=4, manual=man)
pts = [  # label, ms per draft token, acceptance, colour, label offset, ha
    ("Exact", 19.8, 0.626, GREY, (0.0, 0.022), "center"),
    ("4-bit", 19.5, 0.535, GREY, (0.6, 0.0), "left"),
    ("2-bit", 19.4, 0.066, GREY, (0.6, 0.0), "left"),
    ("GLUT before", 17.2, 0.386, DARK, (0.6, -0.006), "left"),
    ("GLUT now", 7.1, 0.428, BLUE, (0.0, 0.022), "center"),
]
ax.annotate("", xy=(7.7, 0.4255), xytext=(16.6, 0.3885),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2, mutation_scale=18))
for lab, t, a, c, (dx, dy), ha in pts:
    ax.scatter([t], [a], s=150, color=c, edgecolor="white", linewidth=2, zorder=3)
    ax.text(t + dx, a + dy, lab, ha=ha, va="bottom" if dy > 0 else "center", fontsize=13.5, color=INK,
            fontweight="bold" if c == BLUE else "normal", linespacing=1.1, zorder=4,
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.9))
ax.set_xlim(2, 24); ax.set_ylim(0.0, 0.70); ax.set_xticks([5, 10, 15, 20]); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
ax.set_xlabel("Draft time per token, ms (lower is faster)", fontsize=13.5, color=INK)
ax.set_ylabel("Acceptance rate α", fontsize=13.5, color=INK)
ax.tick_params(labelsize=12.5, colors=INK2, length=3)
clean(ax, keep=("bottom", "left"))
ax.set_title("Acceptance vs draft cost", fontsize=15.5, pad=8)
ax.text(0.5, -0.15, "Grey lines: projected speedup over the target alone", transform=ax.transAxes,
        fontsize=12, color=INK2, ha="center", va="top")
fig.tight_layout()
save(fig, "tradeoff_2bit_slide.png")
