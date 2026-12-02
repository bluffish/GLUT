"""Builds the edited copy of the final presentation from the exported deck.pptx and the new figures."""
import copy, os, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.expanduser("~/Desktop/GLUT/results/ext/figures/final")
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
p = Presentation(os.path.join(HERE, "deck.pptx"))
S = list(p.slides)


def shape(slide, sid):
    return next(sh for sh in slide.shapes if sh.shape_id == sid)


def remove(sh):
    sh._element.getparent().remove(sh._element)


def pic(slide, name, x, y, w=None, h=None, folder=FIG):
    path = os.path.join(folder, name)
    im = Image.open(path); ar = im.height / im.width
    if w is None: w = h / ar
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(w * ar))


def set_runs(par, parts):
    """Replace a paragraph's runs with (text, bold) parts, keeping the first run's formatting."""
    runs = par._p.findall(A + "r"); tmpl = runs[0]
    for r in runs: par._p.remove(r)
    end = par._p.find(A + "endParaRPr")
    for text, bold in parts:
        r = copy.deepcopy(tmpl); r.find(A + "rPr").set("b", "1" if bold else "0"); r.find(A + "t").text = text
        if end is not None: end.addprevious(r)
        else: par._p.append(r)


def add_par_after(par, parts):
    new = copy.deepcopy(par._p); par._p.addnext(new)
    from pptx.text.text import _Paragraph
    q = _Paragraph(new, par._parent); set_runs(q, parts); return q


def textbox(slide, x, y, w, h, text, size, color, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    r = tf.paragraphs[0].add_run(); r.text = text; f = r.font; f.size = Pt(size); f.bold = bold; f.name = "Arial"; f.color.rgb = RGBColor.from_string(color)
    return tb


# ---- slide 1: title. The original is one full-slide picture; reuse it cropped (title block, photo row) and add the figure.
s = S[0]; full = shape(s, 129); img = os.path.join(HERE, "x/ppt/media/image1.png"); W, H = 2045, 1151
remove(full)
def crop(slide, x0, y0, x1, y1, left, top, scale=1.0):
    pc = slide.shapes.add_picture(img, Inches(left), Inches(top))
    pc.crop_left, pc.crop_right, pc.crop_top, pc.crop_bottom = x0 / W, 1 - x1 / W, y0 / H, 1 - y1 / H
    pc.width, pc.height = Inches((x1 - x0) / W * 10 * scale), Inches((y1 - y0) / H * 5.625 * scale)
    return pc
crop(s, 500, 320, 1545, 640, 0.30, 1.02)                 # title, group, date (5.11 x 1.56 in)
crop(s, 140, 675, 1905, 985, 140 / W * 10, 3.40)          # photos, names, emails, same x as before, a little lower
pic(s, "hero_size_vs_acceptance.png", 5.72, 0.36, w=3.86)

# ---- slide 2: problem and motivation
s = S[1]; tb = shape(s, 136); P = tb.text_frame.paragraphs
set_runs(P[1], [("Speculative decoding: a small drafter guesses γ tokens, the big target checks them in one pass. α = fraction accepted.", False)])
set_runs(P[2], [("At batch size 1 decoding is ", False), ("memory-bound", True), (": time per token ≈ bytes of weights read (≈75 GB/s, 1.7B to 32B).", False)])
set_runs(P[3], [("Quantization collapses below 3 bits: a 2-bit GPTQ drafter reaches ", False), ("α 0.07", True), (", vs 0.65 in BF16, and its step is no faster.", False)])
d = shape(s, 137); ar = d.height / d.width
d.left, d.top, d.width = Inches(6.52), Inches(0.72), Inches(2.95); d.height = int(d.width * ar)
textbox(s, 6.02, 2.90, 3.75, 0.2, "Time per token vs weights read (CPU, 8 threads, measured)", 10, "000000")
pic(s, "problem_time_vs_bytes.png", 6.02, 3.13, w=3.52)

# ---- slide 3: approach and results
s = S[2]; tb = shape(s, 146); P = tb.text_frame.paragraphs
set_runs(P[0], [("Lookup layers", True), (": snap each 4-dim input chunk to the nearest of 16 centroids, add the precomputed rows.", False)])
set_runs(P[2], [("Train the tables", True), (" of the last 14 layers directly on acceptance: the target guides the drafter.", False)])
for par, ch in zip(P, "①②③④"):
    bu = par._p.pPr.find(A + "buChar"); bu.set("char", ch)
    par._p.pPr.find(A + "buClr").find(A + "srgbClr").set("val", "2877D4")
    par._p.pPr.set("marL", "215900"); par._p.pPr.set("indent", "-215900")
old = shape(s, 149); remove(old); pic(s, "results_acceptance_ladder.png", 5.07, 1.40, w=4.56)
old = shape(s, 152); remove(old); pic(s, "results_speedup_same_bytes.png", 5.07, 3.80, w=4.56)
set_runs(shape(s, 150).text_frame.paragraphs[0], [("All at the same bytes: 0.14× BF16.  GLUT reaches 7.6× the acceptance of 2-bit GPTQ and 77% of the BF16 drafter's.", False)])
shape(s, 150).top = Inches(3.19)
cap = shape(s, 153); cap.top = Inches(4.90)
set_runs(cap.text_frame.paragraphs[0], [("2-bit GPTQ is slower than no drafter: 17 ms draft step, 4% of guesses accepted. GLUT: 13 ms, 30% accepted. "
                                         "A BF16 drafter at 7× the bytes is still ahead: 1.37× against GLUT's 1.22× in a second harness (9 ms step, 8 threads).", False)])

# ---- slide 4: novelty and related work
s = S[3]; tb = shape(s, 159); P = tb.text_frame.paragraphs
set_runs(P[1], [("First lookup-table drafter", True), (": lookup errors cost speed, not output quality.", False)])
set_runs(P[2], [("Full-depth lookup LLM that works", True), (": error-cancelling calibration across all 28 layers (α 0.07 → 0.45).", False)])
set_runs(P[3], [("Tables trained on acceptance", True), (", not on matching the weights: ", False), ("+5.2 points", True), (" (95% CI +4.9 to +5.5), same with a second seed.", False)])
set_runs(P[4], [("Lookups end to end", True), (": the output head reads 41 MB per token, not 311 MB; 4.5× faster, top token unchanged >99.99%.", False)])
add_par_after(P[4], [("Same recipe at 1.7B", True), (": Qwen3-1.7B converts unchanged (α 0.41 against the 8B, before table training).", False)])
for par in P[5:9]:
    par._p.getparent().remove(par._p)
tb.width = Inches(4.85)
textbox(s, 5.50, 0.95, 4.2, 0.25, "Closest prior work", 15, "666666", bold=True)
pic(s, "novelty_prior_work.png", 5.47, 1.32, w=4.25)

# ---- slide 5: plan
s = S[4]; tb = shape(s, 165); P = tb.text_frame.paragraphs
add_par_after(P[2], [("Larger targets, no retraining (second harness): GLUT ", False), ("1.22×", True), (" at 8B, ", False), ("1.30×", True),
                     (" at 14B, ", False), ("1.28×", True), (" at 32B.", False)])
old = shape(s, 167); remove(old); pic(s, "plan_layers_trained.png", 6.45, 1.50, w=3.10)
shape(s, 168).top = Inches(4.18)

# ---- slide 7: the two old figures, updated, plus target scaling
s = S[6]
for sid in (178, 179): remove(shape(s, sid))
t = copy.deepcopy(shape(S[4], 164)._element); s.shapes._spTree.append(t)
from pptx.shapes.autoshape import Shape
Shape(t, s.shapes).text_frame.paragraphs[0].runs[0].text = "Backup: updated figures"
pic(s, "backup_draft_step.png", 0.40, 1.15, h=2.75)
pic(s, "backup_acceptance_vs_cost.png", 3.20, 1.10, h=2.80)
pic(s, "backup_speedup_vs_target.png", 6.85, 1.18, h=2.72)
caps = [(0.40, 2.6, "Decode loop in C: the framework overhead of the PyTorch loop is gone."),
        (3.25, 3.3, "Dots: measured speedup over Qwen3-8B alone (C loop, 8 threads). Grey lines: modelled from the measured verify times. Dashed arrows: faster step, then retraining against the 8B."),
        (6.90, 2.8, "Hollow and filled dots are two machines of the same type; both ran the 8B. Target alone = 1×.")]
for x, w, text in caps:
    textbox(s, x, 4.05, w, 0.6, text, 9, "808080")

out = os.path.join(HERE, "GLUT_final_presentation_v2.pptx"); p.save(out); print("saved", out)
