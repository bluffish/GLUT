"""Figures for the final presentation (6-slide deck). Same palette as the deck's own diagrams.
Sources:
  acceptance vs size, ladder      README.md table (prepare.py test, 16 sequences, target Qwen3-1.7B), EXTENSIONS.md
  time vs bytes read              results/ext/e2e_c/ and results/ext/e2e_c17/ (target alone, C loop, 8 threads, r7i.8xlarge),
                                  results/ext/kernels/kernels2_t8.json (the drafter's 196 projections)
  end-to-end 0.80x / 1.08x        teammate's fused-decoder run (speed/e2e3.py); numbers taken from the slides
  map, scaling, step time         results/ext/e2e_c17/*.jsonl, results/ext/e2e_c/*.jsonl, results/ext/e2e/
  layers trained                  results/ext/train_logs/g_last*.log
Run: python final_slide_figs.py   (writes PNGs to ./final/)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, LBLUE, GREY, LGREY, DARK, INK, MUTED = "#2877d4", "#d6e6f8", "#bdbdbd", "#e6e6e6", "#595959", "#222222", "#808080"
plt.rcParams.update({"font.family": ["Arial", "Arial Unicode MS"], "font.size": 8.5, "axes.linewidth": 0.7, "axes.edgecolor": "#9a9a9a",
                     "xtick.color": DARK, "ytick.color": DARK, "axes.labelcolor": DARK, "text.color": INK,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final")
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def clean(ax, left=False):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)


def bars(ax, x, h, w, color, horizontal=False, left=None, lw=2.4, **kw):
    """Bars with softly rounded corners (round-joined edge in the fill colour)."""
    b = (ax.barh(x, h, w, left=left, color=color, edgecolor=color, linewidth=lw, **kw) if horizontal
         else ax.bar(x, h, w, color=color, edgecolor=color, linewidth=lw, **kw))
    for p in b:
        p.set_joinstyle("round")
    return b


def badge(ax, x, y, n, transform=None, r=6.2, color=BLUE):
    ax.plot([x], [y], "o", ms=r * 1.55, mfc="white", mec=color, mew=0.9, transform=transform or ax.transData, clip_on=False, zorder=6)
    ax.text(x, y, str(n), ha="center", va="center_baseline", fontsize=6.6, color=color, fontweight="bold",
            transform=transform or ax.transData, zorder=7)


# ---------------------------------------------------------------- A. title slide: acceptance vs drafter size
xs = [0, 1, 2, 3]
quant = [0.650, 0.565, 0.527, 0.066]           # BF16, 4-bit RTN, 3-bit GPTQ, 2-bit GPTQ (g128)
fig, ax = plt.subplots(figsize=(4.3, 2.75))
ax.fill_between(xs, quant, color=LGREY, alpha=0.55, lw=0)
ax.plot(xs, quant, "-", color=DARK, lw=1.8, solid_capstyle="round", zorder=3)
ax.plot(xs, quant, "o", ms=6, mfc="white", mec=DARK, mew=1.5, zorder=4)
for x, v in zip(xs[:3], quant[:3]):
    ax.text(x, v + 0.035, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=DARK)
ax.text(2.86, 0.052, "2-bit GPTQ  0.07", ha="right", va="center", fontsize=8.5, color=DARK)
ax.text(0.95, 0.40, "weight quantization", ha="center", va="center", fontsize=8.5, color=MUTED)
ax.annotate("", xy=(3, 0.468), xytext=(3, 0.105), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=0, shrinkB=0,
                                                                  mutation_scale=11), zorder=5)
ax.plot([3], [0.502], "o", ms=10.5, mfc=BLUE, mec="white", mew=1.4, zorder=6)
ax.text(3.17, 0.502, "GLUT", ha="left", va="bottom", fontsize=11, fontweight="bold", color=BLUE)
ax.text(3.17, 0.492, "0.50", ha="left", va="top", fontsize=10, fontweight="bold", color=BLUE)
ax.text(3.12, 0.285, "7.6×", ha="left", va="center", fontsize=10, color=BLUE)
ax.set_xticks(xs)
ax.set_xticklabels(["BF16\n1×", "4-bit\n0.27×", "3-bit\n0.20×", "2-bit\n0.14×"], fontsize=8.5)
ax.set_xlabel("Drafter size (× BF16 bytes)", fontsize=8.5, labelpad=4)
ax.set_ylabel("Acceptance rate α", fontsize=8.5)
ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_ylim(0, 0.76)
ax.set_xlim(-0.35, 3.85)
ax.tick_params(axis="x", length=0, pad=5)
clean(ax, left=True)
ax.set_title("Acceptance vs drafter size (Qwen3 0.6B → 1.7B)", fontsize=9, color=INK, pad=7, loc="left")
save(fig, "hero_size_vs_acceptance.png")

# ---------------------------------------------------------------- B. problem slide: decode time follows bytes read
GB = dict(zip(["0.6B", "1.7B", "4B", "8B", "14B", "32B"], [1.192, 3.441, 8.044, 15.136, 27.980, 63.968]))  # layers + output head, BF16
MS = {"1.7B": 46.0, "4B": 110.1, "8B": 200.3, "14B": 376.9, "32B": 844.4}                                   # target alone, C loop
fig, ax = plt.subplots(figsize=(3.6, 2.45))
xx = np.array([0.07, 110])
ax.plot(xx, xx / 75 * 1000, "--", color=GREY, lw=1.1, zorder=1)
ax.text(47, 47 / 75 * 1000 * 0.60, "75 GB/s", rotation=38.5, ha="center", va="center", fontsize=8, color=MUTED)
for k, ms in MS.items():
    ax.plot([GB[k]], [ms], "o", ms=5.5, mfc=DARK, mec="white", mew=0.8, zorder=4)
    ax.text(GB[k] * 0.80, ms * 1.10, k + " target" if k == "32B" else k, ha="right", va="bottom", fontsize=8, color=DARK)
# the drafter's 196 projections (kernel timings): BF16 and 2-bit
ax.plot([0.881], [15.4], "o", ms=5.5, mfc=DARK, mec="white", mew=0.8, zorder=4)
ax.text(0.881 * 1.35, 15.4 * 0.80, "0.6B drafter", ha="left", va="center", fontsize=8, color=DARK)
ax.annotate("", xy=(0.150, 15.05), xytext=(0.74, 15.35), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.0, mutation_scale=8), zorder=3)
ax.plot([0.124], [15.0], "X", ms=7, mfc=DARK, mec="white", mew=0.7, zorder=4)
ax.text(0.092, 15.0 * 1.32, "2-bit GPTQ: no faster", ha="left", va="bottom", fontsize=8, color=DARK)
ax.plot([0.165], [0.165 / 75 * 1000], "o", ms=7.5, mfc="white", mec=BLUE, mew=1.6, zorder=5)
ax.text(0.26, 2.05, "0.14× the bytes:\n≈2 ms if memory-bound", ha="left", va="center", fontsize=8, color=BLUE, linespacing=1.15)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.07, 110); ax.set_ylim(1.1, 1700)
ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"])
ax.minorticks_off()
ax.set_xlabel("Weights read per token (GB)", fontsize=8.5, labelpad=3)
ax.set_ylabel("Time per token (ms)", fontsize=8.5, labelpad=2)
clean(ax, left=True)
save(fig, "problem_time_vs_bytes.png")

# ---------------------------------------------------------------- C. results: acceptance ladder
rows = [("2-bit GPTQ", 0.066, DARK, None), ("① naive\nlookup layers", 0.074, GREY, 1), ("② + layer-by-layer\ncalibration", 0.318, GREY, 2),
        ("② + more\ncalibration data", 0.450, GREY, 2), ("③ + trained\ntables", 0.502, BLUE, 3)]
fig, ax = plt.subplots(figsize=(4.6, 1.78))
fig.subplots_adjust(left=0.01, right=0.99)
ax.axhline(0.650, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.text(-0.42, 0.662, "BF16 drafter 0.65 (7× the bytes)", ha="left", va="bottom", fontsize=7.8, color=MUTED)
for i, (lab, v, c, n) in enumerate(rows):
    bars(ax, [i], [v], 0.56, c, zorder=3)
    ax.text(i, v + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=9,
            fontweight="bold" if c == BLUE else "normal", color=BLUE if c == BLUE else INK)
    tx = ax.get_xaxis_transform()
    ax.text(i, -0.075, lab, transform=tx, ha="center", va="top", fontsize=7.8, color=BLUE if c == BLUE else INK, linespacing=1.15)
ax.set_xticks([]); ax.set_yticks([])
ax.set_ylim(0, 0.76); ax.set_xlim(-0.5, 4.5)
clean(ax)
ax.spines["bottom"].set_color("#9a9a9a")
save(fig, "results_acceptance_ladder.png")

# ---------------------------------------------------------------- D. results: end-to-end speedup, same bytes
# My C loop, Qwen3-8B target (e2e_c17): GLUT 0.6B trained 1.22x measured; 2-bit GPTQ 0.94x estimated from its step time
# (same kernel as BF16, ~16 ms) and acceptance 0.066 (said aloud on the slide, not printed).
G_BIT2, G_GLUT = 0.94, 1.22
fig, ax = plt.subplots(figsize=(4.6, 1.30))
fig.subplots_adjust(left=0.01, right=0.99)
ax.axvline(1.0, ymin=0.10, ymax=0.84, color=DARK, lw=1.0, zorder=5)
ax.text(1.0, 1.66, "Qwen3-8B alone = 1×", ha="center", va="bottom", fontsize=7.8, color=DARK)
bars(ax, [1], [G_BIT2 - 1.0], 0.50, DARK, horizontal=True, left=1.0, zorder=3)
bars(ax, [0], [G_GLUT - 1.0], 0.50, BLUE, horizontal=True, left=1.0, zorder=3)
ax.text(0.803, 1, "2-bit GPTQ", ha="left", va="center", fontsize=9, color=INK)
ax.text(0.803, 0, "GLUT", ha="left", va="center", fontsize=9, fontweight="bold", color=BLUE)
ax.text(0.925, 1, f"{G_BIT2:.2f}×", ha="right", va="center", fontsize=10, color=INK)
ax.text(0.925, 0, f"{G_GLUT:.2f}×", ha="right", va="center", fontsize=10, fontweight="bold", color=BLUE)
ax.text(0.99, -0.82, "← slower", ha="right", va="center", fontsize=7.5, color=MUTED)
ax.text(1.01, -0.82, "faster →", ha="left", va="center", fontsize=7.5, color=MUTED)
ax.set_xlim(0.80, 1.25); ax.set_ylim(-1.05, 2.0)
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
save(fig, "results_speedup_same_bytes.png")

# ---------------------------------------------------------------- E. novelty: closest prior work as a comparison
# Ruled table (top, header and bottom rules only). Claims about prior work are only those already on the slide.
# Axes units are inches so row heights and padding are exact.
W, H = 4.25, 3.55
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
cx = [0.04, 1.62, 2.90]
LH = lambda pt, n=1: n * pt * 1.18 / 72          # height of n lines of text at pt
top = H - 0.04
ax.plot([0, W], [top, top], color=INK, lw=1.1, solid_capstyle="butt")
hy = top - 0.10
for x, t in zip(cx, ["", "Replaced by lookups", "A lookup error costs"]):
    ax.text(x, hy, t, fontsize=8.6, color=MUTED, va="top")
y = hy - LH(8.6) - 0.08
ax.plot([0, W], [y, y], color=INK, lw=0.6, solid_capstyle="butt")
rows = [("MADDNESS", "Blalock & Guttag, 2021", "single layers,\nsmall classifiers", "accuracy"),
        ("LUT-NN", "MobiCom 2023", "whole CNNs\nand BERT", "accuracy"),
        ("Look-ups are not\n(yet) all you need", "2022", "full networks", "accuracy; error\ngrows with depth"),
        ("GLUT", "ours", "all 196 weight\nmatrices of a\n28-layer LLM", "speed only: the\ntarget checks\nevery token")]
for name, sub, scope, cost in rows:
    ours = name == "GLUT"
    if ours:                                        # second rule sets our row apart from prior work
        ax.plot([0, W], [y, y], color=INK, lw=0.6, solid_capstyle="butt")
    yt = y - 0.19
    nl = name.count("\n") + 1
    fs_n, fs_c = (11.5, 9.6) if ours else (10, 9.2)
    col, cc, fw = (BLUE, BLUE, "bold") if ours else (INK, DARK, "normal")
    ax.text(cx[0], yt, name, fontsize=fs_n, fontweight="bold", color=col, va="top", linespacing=1.1)
    ax.text(cx[0], yt - LH(fs_n, nl) - 0.03, sub, fontsize=8.2, color=BLUE if ours else MUTED, va="top")
    ax.text(cx[1], yt, scope, fontsize=fs_c, color=cc, va="top", linespacing=1.18, fontweight=fw)
    ax.text(cx[2], yt, cost, fontsize=fs_c, color=cc, va="top", linespacing=1.18, fontweight=fw)
    lines = max(nl * fs_n / fs_c + 8.2 / fs_c + 0.2, scope.count("\n") + 1, cost.count("\n") + 1)
    y = yt - LH(fs_c, lines) - 0.20
    if not ours and name != rows[2][0]:
        ax.plot([0, W], [y, y], color=LGREY, lw=0.6, solid_capstyle="butt")
ax.plot([0, W], [y, y], color=INK, lw=1.1, solid_capstyle="butt")
print("table bottom at", round(y, 3), "in (should be near 0)")
save(fig, "novelty_prior_work.png")

# ---------------------------------------------------------------- F. plan slide: which layers' tables can be trained
rows = [("None", 0.393, GREY), ("Last 1", 0.418, GREY), ("Last 4", 0.422, GREY), ("Last\n8 to 24", 0.425, BLUE), ("All 28", 0.261, DARK)]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.axhline(0.393, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
for i, (lab, v, c) in enumerate(rows):
    bars(ax, [i], [v], 0.58, c, zorder=3)
    ax.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold" if c == BLUE else "normal",
            color=BLUE if c == BLUE else INK)
ax.text(4, 0.405, "collapses", ha="center", va="bottom", fontsize=8, color=DARK)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=8.5, color=INK, linespacing=1.1)
ax.tick_params(axis="x", length=0, pad=5)
ax.set_yticks([]); ax.set_ylim(0, 0.50); ax.set_xlim(-0.55, 4.55)
clean(ax); ax.spines["bottom"].set_color("#9a9a9a")
save(fig, "plan_layers_trained.png")

# ---------------------------------------------------------------- G1. backup: one draft step, PyTorch loop vs C loop
fig, ax = plt.subplots(figsize=(3.15, 2.5))
grp = [("BF16 drafter", 51.0, 16.1), ("GLUT", 30.0, 9.2)]
for g, (name, py, c) in enumerate(grp):
    x0 = g * 2.6
    bars(ax, [x0], [py], 0.82, GREY, zorder=3)
    bars(ax, [x0 + 1.0], [c], 0.82, BLUE if name == "GLUT" else DARK, zorder=3)
    ax.text(x0, py + 1.0, f"{py:.0f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.text(x0 + 1.0, c + 1.0, f"{c:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold" if name == "GLUT" else "normal",
            color=BLUE if name == "GLUT" else INK)
    ax.text(x0 + 0.5, -0.165, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.8,
            color=BLUE if name == "GLUT" else INK, fontweight="bold" if name == "GLUT" else "normal")
ax.plot([3.12, 4.08], [2.2, 2.2], color="white", lw=1.0, ls=(0, (3, 2.2)), zorder=5)
ax.annotate("memory\nfloor ≈2", xy=(4.1, 2.2), xytext=(4.45, 9.5), ha="left", va="center", fontsize=7.6, color=BLUE, linespacing=1.05,
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, shrinkA=1, shrinkB=1))
ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(["PyTorch\nloop", "C\nloop"] * 2, fontsize=7.8, color=DARK, linespacing=1.05)
ax.tick_params(axis="x", length=0, pad=3)
ax.set_yticks([]); ax.set_ylim(0, 58); ax.set_xlim(-0.65, 5.6)
clean(ax); ax.spines["bottom"].set_color("#9a9a9a")
ax.set_title("One draft step, ms", fontsize=9, color=INK, pad=6, loc="left")
save(fig, "backup_draft_step.png")

# ---------------------------------------------------------------- G2. backup: acceptance vs draft cost, 8B target, measured
T = 200.3
V = np.array([1.055, 1.258, 1.47, 1.72]) * T        # measured verify time for draft lengths 1 to 3 (4 extrapolated), C loop, 8B


def model(a, d):
    best = np.zeros_like(a)
    for g in range(1, 5):
        tok = (1 - a ** (g + 1)) / (1 - a)
        best = np.maximum(best, tok * T / (V[g - 1] + g * d))
    return best


# same look as the earlier tradeoff_slide.png: tight range, inline line labels, one arrow, caption under the plot.
# Exact 1.7B (44.2 ms, 0.685, 1.35x) is off this range and left out.
X0, X1, Y0, Y1 = 2, 22, 0.28, 0.65
dd, aa = np.meshgrid(np.linspace(X0, X1, 300), np.linspace(Y0, Y1, 300))
Z = model(aa, dd)
fig, ax = plt.subplots(figsize=(3.6, 2.75))
levels = [1.2, 1.3, 1.4, 1.5]
cs = ax.contour(dd, aa, Z, levels=levels, colors="#d2d2d2", linewidths=0.9, zorder=1)
man = []
for L in levels:                       # label each line at x = 20 ms if it crosses there, else where it leaves the top edge
    col = Z[:, np.argmin(abs(dd[0] - 20))]
    a20 = np.interp(L, col, aa[:, 0]) if col.min() < L < col.max() else None
    if a20 is not None and Y0 + 0.015 < a20 < Y1 - 0.02:
        man.append((20, a20))
    else:
        row = Z[np.argmin(abs(aa[:, 0] - (Y1 - 0.03)))]
        if row.min() < L < row.max():
            man.append((np.interp(-L, -row, dd[0]), Y1 - 0.03))
ax.clabel(cs, fmt=lambda v: f"{v:.1f}×", fontsize=7.2, colors=MUTED, inline_spacing=3, manual=man)
need = 0.51                            # alpha at GLUT's step that the model puts on the same line as exact 0.6B
ax.annotate("", xy=(9.16, need - 0.006), xytext=(9.16, 0.409), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, ls=(0, (3, 2)),
                                                                              mutation_scale=9, shrinkA=0, shrinkB=0), zorder=3)
ax.plot([9.16], [need], "o", ms=6.5, mfc="white", mec=BLUE, mew=1.3, zorder=5)
ax.text(9.9, need, "α 0.51 matches exact", ha="left", va="center", fontsize=8, color=BLUE, style="italic",
        bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9), zorder=4)
pts = [("Exact 0.6B", 16.1, 0.556, GREY, (0.0, 0.017), "center", "normal"),
       ("GLUT 1.7B,\nuntrained", 17.4, 0.411, DARK, (-0.75, 0.0), "right", "normal"),
       ("GLUT 0.6B", 9.16, 0.397, BLUE, (0.0, -0.016), "center", "bold")]
for lab, t, a, c, (dx, dy), ha, fw in pts:
    ax.plot([t], [a], "o", ms=8.5, mfc=c, mec="white", mew=1.4, zorder=6)
    ax.text(t + dx, a + dy, lab, ha=ha, va="bottom" if dy > 0 else ("top" if dy < -0.01 else "center"), fontsize=8.8, color=BLUE if c == BLUE else INK,
            fontweight=fw, linespacing=1.05, zorder=6, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9))
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
ax.set_xticks([5, 10, 15, 20]); ax.set_yticks([0.3, 0.4, 0.5, 0.6])
ax.set_xlabel("Draft step, ms (lower is faster)", fontsize=8.5, labelpad=3)
ax.set_ylabel("Acceptance α against Qwen3-8B", fontsize=8.5, labelpad=3)
clean(ax, left=True)
ax.set_title("Acceptance vs draft cost", fontsize=9.5, color=INK, pad=6)
ax.text(0.5, -0.215, "Grey lines: modelled speedup over the 8B alone. Measured: exact 1.37×, GLUT 1.22×.", transform=ax.transAxes,
        fontsize=7.4, color=MUTED, ha="center", va="top")
save(fig, "backup_acceptance_vs_cost.png")

# ---------------------------------------------------------------- G3. backup: speedup vs target size
# two machines of the same type; each ran the 8B, so each gets its own segment
m1 = dict(x=[0, 1, 1.93], exact=[46.0 / 41.12, 110.10 / 89.13, 202.60 / 159.08], glut=[46.0 / 43.71, 110.10 / 97.11, 202.60 / 176.23])
m2 = dict(x=[2.07, 3, 4], exact=[200.3 / 146.5, 376.9 / 263.5, 844.4 / 588.1], glut=[200.3 / 163.7, 376.9 / 290.1, 844.4 / 659.4])
fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
ax.text(4.9, 0.992, "target alone", ha="right", va="top", fontsize=7.6, color=MUTED)
for m, mfc_e, mfc_g in ((m1, "white", "white"), (m2, DARK, BLUE)):
    ax.plot(m["x"], m["exact"], "-o", color=DARK, lw=1.6, ms=5, mfc=mfc_e, mec=DARK, mew=1.1, zorder=4)
    ax.plot(m["x"], m["glut"], "-o", color=BLUE, lw=2.0, ms=5.5, mfc=mfc_g, mec=BLUE, mew=1.2, zorder=5)
    for k, x in enumerate(m["x"]):
        dx = -0.16 if x == 1.93 else (0.16 if x == 2.07 else 0)
        ax.text(x + dx, m["exact"][k] + 0.024, f"{m['exact'][k]:.2f}×", ha="center", va="bottom", fontsize=7.6, color=DARK)
        ax.text(x + dx, m["glut"][k] - 0.026, f"{m['glut'][k]:.2f}×", ha="center", va="top", fontsize=8, fontweight="bold", color=BLUE,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"), zorder=3)
ax.text(4.3, m2["exact"][2], "BF16\n0.6B", ha="left", va="center", fontsize=8, color=DARK, linespacing=1.05)
ax.text(4.3, m2["glut"][2], "GLUT\n0.6B", ha="left", va="center", fontsize=8, color=BLUE, fontweight="bold", linespacing=1.05)
ax.set_xticks(range(5)); ax.set_xticklabels(["1.7B", "4B", "8B", "14B", "32B"], fontsize=8.5, color=INK)
ax.set_xlabel("Qwen3 target (no retraining)", fontsize=8.5, labelpad=3)
ax.tick_params(axis="x", length=0, pad=4)
ax.set_yticks([]); ax.set_ylim(0.915, 1.56); ax.set_xlim(-0.4, 5.05)
clean(ax); ax.spines["bottom"].set_color("#9a9a9a")
ax.set_title("End-to-end speedup vs target size", fontsize=9, color=INK, pad=6, loc="left")
save(fig, "backup_speedup_vs_target.png")

# ---------------------------------------------------------------- A2. title slide (alternative): acceptance vs draft step time
# x: one draft step in the C loop, 8 threads (results/ext/e2e_c17): BF16 16.1 ms, GLUT 9.2 ms. The 2-bit drafter was not timed in
#    that loop; it is placed at 16.1 * 14.996 / 15.433 = 15.6 ms from the projection timings in kernels2_t8.json.
# y: README test acceptance against Qwen3-1.7B. 0.074 (tables with no calibration) is from the teammate's slide.
# end-to-end speedups are against Qwen3-8B (e2e_c17).
X_BF, X_Q2, X_G = 16.1, 16.1 * 14.996 / 15.433, 9.2
fig, ax = plt.subplots(figsize=(4.6, 2.9))
# what the tables buy: a faster step
ax.plot([X_BF, X_BF], [0.685, 0.765], color=GREY, lw=0.7, ls=(0, (1, 2)), zorder=1)
ax.plot([X_G, X_G], [0.545, 0.765], color=GREY, lw=0.7, ls=(0, (1, 2)), zorder=1)
ax.annotate("", xy=(X_G, 0.765), xytext=(X_BF, 0.765), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3, shrinkA=0, shrinkB=0,
                                                                        mutation_scale=9), zorder=4)
ax.text((X_G + X_BF) / 2, 0.782, "lookup tables: step 1.75× faster", ha="center", va="bottom", fontsize=8.5, color=BLUE)
# 2-bit quantization: straight down
ax.annotate("", xy=(X_Q2, 0.105), xytext=(X_BF, 0.612), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5, shrinkA=0, shrinkB=0,
                                                                         mutation_scale=10), zorder=3)
ax.text(16.75, 0.36, "2-bit quantization:\nno faster", ha="left", va="center", fontsize=8, color=MUTED, linespacing=1.15)
ax.plot([X_BF], [0.650], "o", ms=7, mfc="white", mec=DARK, mew=1.6, zorder=5)
ax.text(16.95, 0.662, "BF16  0.65", ha="left", va="bottom", fontsize=9.5, color=DARK, fontweight="bold")
ax.text(16.95, 0.650, "1.37× end to end", ha="left", va="top", fontsize=7.8, color=MUTED)
ax.plot([X_Q2], [0.066], "o", ms=6, mfc="white", mec=DARK, mew=1.5, zorder=5)
ax.text(X_Q2 + 0.75, 0.066, "2-bit GPTQ  0.07", ha="left", va="center", fontsize=8.5, color=DARK)
# what calibration and training buy: acceptance
ax.plot([X_G, X_G], [0.074, 0.502], "-", color=BLUE, lw=1.6, zorder=4)
ax.annotate("", xy=(X_G, 0.415), xytext=(X_G, 0.33), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=0, shrinkB=0,
                                                                     mutation_scale=11), zorder=4)
for v in (0.074, 0.318, 0.450):
    ax.plot([X_G], [v], "o", ms=5.2, mfc="white", mec=BLUE, mew=1.3, zorder=5)
ax.plot([X_G], [0.502], "o", ms=10.5, mfc=BLUE, mec="white", mew=1.4, zorder=6)
for v, s in ((0.074, "tables, no calibration  0.07"), (0.318, "same data as GPTQ  0.32"), (0.450, "+ more data  0.45"),
             (0.508, "+ trained tables")):
    ax.text(X_G - 0.75, v, s, ha="right", va="center", fontsize=7.8, color=BLUE)
ax.text(X_G + 0.8, 0.514, "GLUT  0.50", ha="left", va="bottom", fontsize=11, fontweight="bold", color=BLUE)
ax.text(X_G + 0.8, 0.502, "1.22× end to end", ha="left", va="top", fontsize=7.8, color=MUTED)
ax.set_xlim(0, 23.2); ax.set_ylim(0, 0.84)
ax.set_xticks([0, 5, 10, 15, 20]); ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("One draft step, ms (lower is faster)", fontsize=8.5, labelpad=3)
ax.set_ylabel("Acceptance rate α", fontsize=8.5)
clean(ax, left=True)
ax.spines["left"].set_bounds(0, 0.7)
ax.set_title("Acceptance vs draft step time (Qwen3-0.6B drafter)", fontsize=9, color=INK, pad=7, loc="left")
save(fig, "hero_acceptance_vs_step.png")
print("wrote", sorted(os.listdir(OUT)))
