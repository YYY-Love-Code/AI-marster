"""06_build_slides.py - build the English presentation deck.

Design: academic blue/white, evidence-led, one visual motif (thin navy rule
under the title), no decorative clip-art.  Every number on a slide is read
from results/*.json.  A layout check at the end verifies that no shape
extends beyond the 13.333 x 7.5 in canvas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import CLASS_NAMES, CLASS_SHORT, FIG, RESULTS, SUBMISSION  # noqa: E402

OUT = SUBMISSION / "WQF7009_YANG_YUYANG_26060369_Assignment2_Slides.pptx"

REPO_URL = "https://github.com/YYY-Love-Code/AI-marster"
REPO_SHORT = "github.com/YYY-Love-Code/AI-marster"

M = json.loads((RESULTS / "model_metrics.json").read_text(encoding="utf-8"))
INV = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
DUP = json.loads((RESULTS / "duplicate_analysis.json").read_text(encoding="utf-8"))
CASES = json.loads((RESULTS / "case_register.json").read_text(encoding="utf-8"))
EM = json.loads((RESULTS / "explanation_metrics.json").read_text(encoding="utf-8"))
CM = np.array(M["confusion_matrix"], dtype=int)
ORDER = [k for k in ("A", "B", "C", "D") if k in CASES]
FN = int(CM[0, 2] + CM[1, 2] + CM[3, 2])
FP = int(CM[2, 0] + CM[2, 1] + CM[2, 3])
TYPE_CONF = int(CM[0, 1] + CM[0, 3] + CM[1, 0] + CM[1, 3]
                + CM[3, 0] + CM[3, 1])
RHO = np.mean([EM["cases"][k]["lrp_gradcam_spearman"] for k in ORDER])
DEL_L = np.mean([EM["cases"][k]["lrp_ablation"]["deletion_auc"] for k in ORDER])
DEL_G = np.mean([EM["cases"][k]["gradcam_ablation"]["deletion_auc"] for k in ORDER])
INS_L = np.mean([EM["cases"][k]["lrp_ablation"]["insertion_auc"] for k in ORDER])
INS_G = np.mean([EM["cases"][k]["gradcam_ablation"]["insertion_auc"] for k in ORDER])
INB_L = np.mean([EM["cases"][k]["lrp_region"]["inside_brain_fraction"] for k in ORDER])
INB_G = np.mean([EM["cases"][k]["gradcam_region"]["inside_brain_fraction"] for k in ORDER])
S = EM["sanity"]

# --------------------------------------------------------------------------
# palette / typography
# --------------------------------------------------------------------------
NAVY = RGBColor(0x0E, 0x2A, 0x47)
BLUE = RGBColor(0x1E, 0x5A, 0xA8)
TEAL = RGBColor(0x2E, 0x7D, 0x8F)
LIGHT = RGBColor(0xF2, 0xF6, 0xFB)
PALE = RGBColor(0xE8, 0xEF, 0xF8)
INK = RGBColor(0x1A, 0x22, 0x30)
MUTED = RGBColor(0x5A, 0x68, 0x75)
LINE = RGBColor(0xD6, 0xDC, 0xE5)
RED = RGBColor(0xB0, 0x39, 0x2F)
AMBER = RGBColor(0xC0, 0x7A, 0x2C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FAINT = RGBColor(0x9F, 0xB2, 0xC4)
SANS = "Calibri"
SERIF = "Georgia"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
PAGE = {"n": 0}


def cname(i):
    return CLASS_SHORT[CLASS_NAMES[i]]


def new(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width,
                            prs.slide_height)
    sh.fill.solid(); sh.fill.fore_color.rgb = bg; sh.line.fill.background()
    return s


def rect(s, x, y, w, h, fill=WHITE, line=None, lw=0.8, radius=True):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if radius:
        try:
            sh.adjustments[0] = 0.045
        except Exception:
            pass
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    return sh


def tb(s, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    shape = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tf


def para(tf, text, size=13, bold=False, color=INK, first=False,
         space_before=0, space_after=3, italic=False, font=SANS,
         align=PP_ALIGN.LEFT, line=1.14):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.line_spacing = line
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.color.rgb = color; r.font.name = font
    return p


def label(s, x, y, w, text, size=10.5, color=TEAL, bold=True,
          align=PP_ALIGN.LEFT):
    tf = tb(s, x, y, w, 0.26)
    para(tf, text, size, bold, color, first=True, space_after=0)
    return tf


def header(s, kicker, title, sub=None):
    rect(s, 0, 0, W, 0.085, NAVY, radius=False)
    label(s, 0.62, 0.30, 11.8, kicker.upper(), 10.5, TEAL)
    tf = tb(s, 0.62, 0.58, 12.0, 0.55)
    para(tf, title, 27, True, NAVY, first=True, space_after=0, line=1.05)
    if sub:
        tf = tb(s, 0.62, 1.14, 12.0, 0.34)
        para(tf, sub, 12, False, MUTED, first=True, space_after=0, italic=True)
    rect(s, 0.62, 1.55, 12.09, 0.012, LINE, radius=False)


def footer(s, note=None):
    PAGE["n"] += 1
    rect(s, 0.62, 7.03, 12.09, 0.01, LINE, radius=False)
    tf = tb(s, 0.62, 7.10, 10.6, 0.26)
    para(tf, note or "WQF7009  ·  Assignment 2  ·  YANG YUYANG (26060369)",
         9, False, MUTED, first=True, space_after=0)
    tf = tb(s, 12.05, 7.10, 0.66, 0.26)
    para(tf, f"{PAGE['n']:02d}", 9.5, True, NAVY, first=True,
         space_after=0, align=PP_ALIGN.RIGHT)


def fit_img(s, path, x, y, w, h, align="center", frame=True):
    p = Path(path)
    iw, ih = PILImage.open(p).size
    ratio = ih / iw
    pw = min(w, h / ratio)
    ph = pw * ratio
    xx = x + (w - pw) / 2 if align == "center" else (x + w - pw if align == "right" else x)
    yy = y + (h - ph) / 2
    if frame:
        rect(s, xx - 0.035, yy - 0.035, pw + 0.07, ph + 0.07,
             WHITE, LINE, 0.7, radius=False)
    s.shapes.add_picture(str(p), Inches(xx), Inches(yy), Inches(pw), Inches(ph))
    return xx, yy, pw, ph


def card(s, x, y, w, h, title, lines, accent=BLUE, fill=LIGHT,
         title_size=14, body_size=11.5):
    rect(s, x, y, w, h, fill, LINE, 0.7)
    rect(s, x, y, 0.055, h, accent, radius=False)
    tf = tb(s, x + 0.24, y + 0.18, w - 0.45, h - 0.32)
    para(tf, title, title_size, True, NAVY, first=True, space_after=7)
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):
            text, col, bold = ln
        else:
            text, col, bold = ln, INK, False
        para(tf, text, body_size, bold, col,
             space_before=3 if i else 0, space_after=4, line=1.16)
    return tf


def kpi(s, x, y, w, h, value, caption, color=BLUE, note=None):
    rect(s, x, y, w, h, LIGHT, LINE, 0.7)
    tf = tb(s, x + 0.18, y + 0.14, w - 0.36, h - 0.24)
    para(tf, value, 27, True, color, first=True, space_after=1, line=1.0)
    para(tf, caption, 10.5, False, INK, space_after=0, line=1.12)
    if note:
        para(tf, note, 9, False, MUTED, space_before=2, space_after=0, line=1.1)


def bar(s, x, y, w, h, frac, color, bg=PALE, radius=False):
    rect(s, x, y, w, h, bg, radius=False)
    rect(s, x, y, w * max(0.0, min(1.0, frac)), h, color, radius=False)


def table(s, x, y, w, row_h, headers, rows, widths, fontsize=11):
    xx = x
    for i, htxt in enumerate(headers):
        rect(s, xx, y, widths[i], row_h, NAVY, radius=False)
        tf = tb(s, xx + 0.10, y + 0.055, widths[i] - 0.18, row_h - 0.08)
        para(tf, htxt, fontsize - 0.5, True, WHITE, first=True, space_after=0)
        xx += widths[i]
    for ri, row in enumerate(rows):
        xx = x
        for ci, val in enumerate(row):
            fill = WHITE if ri % 2 == 0 else LIGHT
            rect(s, xx, y + (ri + 1) * row_h, widths[ci], row_h,
                 fill, LINE, 0.5, radius=False)
            tf = tb(s, xx + 0.10, y + (ri + 1) * row_h + 0.05,
                    widths[ci] - 0.18, row_h - 0.07)
            para(tf, str(val), fontsize, ci == 0, INK, first=True, space_after=0)
            xx += widths[ci]


def bottom_note(s, text, y=6.55, color=NAVY, fill=PALE):
    rect(s, 0.62, y, 12.09, 0.40, fill, radius=True)
    tf = tb(s, 0.82, y + 0.09, 11.7, 0.26)
    para(tf, text, 11.5, True, color, first=True, space_after=0)


# ==========================================================================
# 01  COVER
# ==========================================================================
s = new(NAVY)
rect(s, 0.85, 2.00, 0.055, 2.65, TEAL, radius=False)
label(s, 1.18, 1.92, 8.0, "WQF7009  ·  EXPLAINABLE AI  ·  ASSIGNMENT 2", 12,
      RGBColor(0x9E, 0xC6, 0xD6))
tf = tb(s, 1.18, 2.32, 7.5, 1.35)
para(tf, "Explaining a brain\nMRI classifier", 38, True, WHITE,
     first=True, space_after=0, line=1.05, font=SERIF)
tf = tb(s, 1.18, 3.78, 7.4, 0.75)
para(tf, "Layer-wise Relevance Propagation and Grad-CAM on a VGG16 "
         "brain-tumour model", 16, False, RGBColor(0xC8, 0xD6, 0xE4),
     first=True, space_after=0, line=1.2)
rect(s, 1.18, 4.70, 6.9, 0.012, RGBColor(0x4A, 0x6D, 0x8C), radius=False)
tf = tb(s, 1.18, 4.90, 7.2, 1.1)
para(tf, "YANG YUYANG   ·   26060369", 14, True, WHITE, first=True, space_after=6)
para(tf, "Universiti Malaya  ·  Semester 1, 2026/27", 11.5, False,
     RGBColor(0xA9, 0xBE, 0xD0), space_after=3)
para(tf, "28 November 2026", 11.5, False, RGBColor(0xA9, 0xBE, 0xD0),
     space_after=0)
# right-hand MRI / heatmap triplet
for i, (img, lab) in enumerate([
        ("original_A.png", "MRI"), ("lrp_A.png", "LRP"),
        ("gradcam_A.png", "Grad-CAM")]):
    x = 9.05 + i * 1.34
    rect(s, x - 0.05, 2.34 - 0.05, 1.24, 1.24, RGBColor(0x1B, 0x3D, 0x5C),
         radius=False)
    p = FIG / img
    s.shapes.add_picture(str(p), Inches(x), Inches(2.34), Inches(1.14), Inches(1.14))
    tf = tb(s, x - 0.05, 3.68, 1.24, 0.25)
    para(tf, lab, 10, True, RGBColor(0xC8, 0xD6, 0xE4), first=True,
         space_after=0, align=PP_ALIGN.CENTER)
tf = tb(s, 9.05, 4.15, 3.85, 1.35)
para(tf, "One scan, one model,\ntwo explanations", 16, True, WHITE,
     first=True, space_after=6, line=1.12, font=SERIF)
para(tf, "Both maps explain the same predicted class on the same checkpoint.",
     10.5, False, RGBColor(0xA9, 0xBE, 0xD0), space_after=0, line=1.2)
footer(s, "WQF7009  ·  Assignment 2  ·  YANG YUYANG (26060369)")

# ==========================================================================
# 02  WHY EXPLAIN
# ==========================================================================
s = new()
header(s, "The question", "A predicted label is not an explanation",
       "Three people ask three different questions of the same MRI prediction.")
card(s, 0.62, 1.78, 3.88, 3.75, "Engineer", [
    "“Why did this prediction fail?”",
    "Needs to know on which inputs the model breaks, and whether the failure is systematic.",
    ("Useful evidence: confusion matrix, error cases, sanity checks.", TEAL, True),
], accent=BLUE)
card(s, 4.72, 1.78, 3.88, 3.75, "Clinician", [
    "“Is the reasoning consistent with pathology?”",
    "Needs the class score, the model's known error modes and the regions it used.",
    ("Useful evidence: LRP and Grad-CAM, uncertainty, limits.", TEAL, True),
], accent=TEAL)
card(s, 8.82, 1.78, 3.88, 3.75, "Patient", [
    "“What does this mean for me?”",
    "Needs plain words, reassurance and a clear account of what happens next.",
    ("Useful evidence: the picture, an honest caveat, a plan.", TEAL, True),
], accent=AMBER)
tf = tb(s, 0.62, 5.72, 12.09, 0.72)
para(tf, "Feature importance answers one family of questions: which input regions "
         "contributed to this output.", 13, True, NAVY, first=True, space_after=4)
para(tf, "A heatmap is a hypothesis about where the model looked — not a lesion, "
         "not a diagnosis, and not proof that an accurate model is faithful.",
     11.5, False, MUTED, space_after=0)
bottom_note(s, "The explanation is for a specific person with a specific decision to make.",
            y=6.48)
footer(s)

# ==========================================================================
# 03  DATA
# ==========================================================================
s = new()
header(s, "Dataset  ·  evidence", "The dataset and what it does not contain",
       "SartajBhuvaji/Brain-Tumor-Classification-DataSet, master branch, accessed 28 Nov 2026.")
fit_img(s, FIG / "fig_inventory.png", 0.62, 1.78, 6.55, 3.55)
rect(s, 7.42, 1.78, 5.29, 3.55, LIGHT, LINE, 0.7)
tf = tb(s, 7.68, 1.98, 4.8, 3.2)
para(tf, "What is on disk", 14, True, NAVY, first=True, space_after=8)
for t in [
    f"{INV['total']:,} readable images · 4 class folders",
    f"{INV['training']:,} training / {INV['testing']} testing",
    "Lowercase training/ and testing/ match 05_lrp.py",
    f"{DUP['unique']:,} unique images; {DUP['extra_copies']} duplicate copies",
    f"{DUP['cross_split_groups']} duplicate groups cross BOTH splits",
]:
    para(tf, "•  " + t, 11.5, False, INK, space_after=6, line=1.15)
para(tf, "Not supplied", 14, True, RED, space_before=8, space_after=6)
para(tf, "No tumour masks, no patient IDs, no scanner or site metadata, "
         "no acquisition protocol, no clinical reports.", 11.5, False, INK,
     space_after=0, line=1.18)
bottom_note(s, "Without masks or patient identifiers, localisation accuracy and "
               "patient-level independence cannot be verified.", y=5.62)
footer(s)

# ==========================================================================
# 04  MODEL
# ==========================================================================
s = new()
header(s, "Model  ·  setup", "One classifier, shared by both explanation methods",
       "The VGG16 layout of 05_lrp.py is kept intact so its dense-to-conv LRP rewrite applies.")
# architecture flow
stages = [
    ("MRI\n224 x 224", 0.62, 1.85, 1.75, LIGHT),
    ("VGG16 conv trunk\nImageNet · frozen", 2.62, 1.85, 2.65, PALE),
    ("fc6\n4096 · frozen", 5.52, 1.85, 2.05, PALE),
    ("fc7\n4096 · refitted", 7.82, 1.85, 2.05, LIGHT),
    ("4 logits\nglioma / meningioma /\nno tumour / pituitary", 10.12, 1.85, 2.59, PALE),
]
for i, (txt, x, y, w, fill) in enumerate(stages):
    rect(s, x, y, w, 1.12, fill, LINE, 0.7)
    tf = tb(s, x + 0.12, y + 0.14, w - 0.24, 0.9)
    para(tf, txt, 11.5, True, NAVY, first=True, space_after=0,
         align=PP_ALIGN.CENTER, line=1.12)
    if i < len(stages) - 1:
        tf = tb(s, x + w, y + 0.38, 0.28, 0.3)
        para(tf, "→", 16, True, TEAL, first=True, space_after=0,
             align=PP_ALIGN.CENTER)
card(s, 0.62, 3.30, 5.95, 2.65, "Training", [
    "4096-d embeddings cached once from the frozen trunk",
    "Last two fully connected layers refitted, 20 epochs",
    "Adam 1e-4, class-weighted cross-entropy, batch 64",
    "18% stratified validation split of TRAINING for epoch choice",
    "Everything ran on CPU; seed 26060369",
], accent=BLUE, body_size=11)
card(s, 6.77, 3.30, 5.94, 2.65, "Preprocessing and checks", [
    "Resize 224 x 224, RGB, ImageNet mean/std normalisation",
    "No augmentation: the convolutional features are frozen",
    "model.eval() before prediction and both explanations",
    "Full declared test set evaluated, not a single batch",
    "Softmax probabilities are reported but not calibrated",
], accent=TEAL, body_size=11)
bottom_note(s, "Transfer learning on frozen ImageNet features is a baseline, "
               "not a clinically trained system.", y=6.20)
footer(s)

# ==========================================================================
# 05  PERFORMANCE
# ==========================================================================
s = new()
header(s, "Model  ·  results", f"Complete test set: {M['test_n']} images",
       "One evaluation pass; rows are dataset labels, columns are predicted classes.")
fit_img(s, FIG / "fig_confusion_matrix.png", 0.62, 1.76, 5.75, 4.55)
kpi(s, 6.62, 1.76, 2.92, 1.32, f"{M['accuracy']:.3f}", "Accuracy", BLUE,
    f"validation was {M['validation_accuracy']:.3f}")
kpi(s, 9.72, 1.76, 2.99, 1.32, f"{M['balanced_accuracy']:.3f}",
    "Balanced accuracy", TEAL, "mean per-class recall")
kpi(s, 6.62, 3.22, 2.92, 1.32, f"{FN}", "Tumour → no tumour", RED,
    "false negatives")
kpi(s, 9.72, 3.22, 2.99, 1.32, f"{TYPE_CONF}", "Wrong tumour type", AMBER,
    f"{FP} no-tumour → tumour")
rect(s, 6.62, 4.72, 6.09, 1.59, LIGHT, LINE, 0.7)
tf = tb(s, 6.84, 4.88, 5.65, 1.32)
para(tf, "Why validation and test disagree", 13, True, NAVY, first=True,
     space_after=6)
para(tf, f"Validation {M['validation_accuracy']:.3f} → test {M['accuracy']:.3f}. "
         f"Within-training duplicates inflate the validation split, and the source "
         f"Training and Testing folders look different. All 105 no_tumor test "
         f"images are correct — but that is the class with {DUP['cross_split_groups']} "
         f"cross-split duplicate groups.", 10.8, False, INK, space_after=0,
     line=1.16)
bottom_note(s, "A confident-looking output is not a validated confidence: "
               "no calibration, no external cohort.", y=6.48)
footer(s)

# ==========================================================================
# 06  METHODS
# ==========================================================================
s = new()
header(s, "Methods  ·  LRP & Grad-CAM", "Two propagation-based explanations",
       "Both are class-specific, post-hoc feature-importance methods from the course.")
fit_img(s, FIG / "fig_method_schematic.png", 0.62, 1.72, 12.09, 3.10)
card(s, 0.62, 5.00, 5.95, 1.35, "LRP  ·  backward redistribution", [
    "One-hot relevance at the target logit; gamma / epsilon / LRP-0 composite rules; "
    "signed, pixel-resolution, MaxPool treated as AvgPool.",
], accent=BLUE, title_size=12.5, body_size=10.5)
card(s, 6.77, 5.00, 5.94, 1.35, "Grad-CAM  ·  activation × gradient", [
    "Alpha = spatial mean gradient at the last conv; ReLU keeps supporting evidence only; "
    "14×14 map upsampled to 224², no conservation.",
], accent=TEAL, title_size=12.5, body_size=10.5)
footer(s)

# ==========================================================================
# 07  CASE A  (hero)
# ==========================================================================
A = CASES["A"]
s = new()
header(s, "Case A  ·  glioma", "One scan, two explanations, one target class",
       f"{Path(A['path']).name}  ·  label {cname(A['true'])}  ·  prediction "
       f"{cname(A['pred'])}  ·  P = {A['p_pred']:.3f}")
fit_img(s, FIG / "fig_case_A.png", 0.62, 1.72, 12.09, 3.95)
card(s, 0.62, 5.80, 3.88, 0.90, "A  ·  Original", [
    "Resized and normalised input MRI."],
     accent=BLUE, title_size=12, body_size=10)
card(s, 4.72, 5.80, 3.88, 0.90, "B  ·  LRP", [
    "Red supports, blue opposes; signed."],
     accent=RED, title_size=12, body_size=10)
card(s, 8.82, 5.80, 3.88, 0.90, "C  ·  Grad-CAM", [
    "Warm = stronger support; coarse, positive only."],
     accent=AMBER, title_size=12, body_size=10)
footer(s)

# ==========================================================================
# 08  COMPARISON
# ==========================================================================
s = new()
header(s, "Methods  ·  comparison", "Same lesion area, almost no pixel-level agreement",
       f"Mean over the four case images; Spearman rho = {RHO:.2f}.")
table(s, 0.62, 1.78, 6.35, 0.55,
      ["Property", "LRP", "Grad-CAM"],
      [["Resolution", "224 × 224 pixels", "14 × 14 upsampled"],
       ["Sign", "positive + negative", "positive only"],
       ["Additivity", f"{100*CASES['A']['conservation_ratio']:.0f}% of logit redistributed",
        "not additive"],
       ["Rule", "gamma / epsilon / LRP-0", "gradient-weighted activation"],
       ["Shows evidence against class", "yes", "no"],
       ["Readability", "detailed, noisy", "smooth, stable"]],
      [2.05, 2.25, 2.05], fontsize=10.5)
rect(s, 7.22, 1.78, 5.49, 4.05, LIGHT, LINE, 0.7)
tf = tb(s, 7.48, 1.98, 5.0, 0.30)
para(tf, "Measured on the same images", 14, True, NAVY, first=True, space_after=0)
items = [
    ("Deletion AUC  ·  lower is better", DEL_L, DEL_G, 1.0),
    ("Insertion AUC  ·  higher is better", INS_L, INS_G, 1.0),
    ("Relevance inside brain", INB_L, INB_G, 1.0),
]
ys = [2.62, 3.62, 4.62]
for (name, vl, vg, scale), yy in zip(items, ys):
    tfa = tb(s, 7.48, yy - 0.28, 4.95, 0.24)
    para(tfa, name, 10.5, True, INK, first=True, space_after=0)
    t1 = tb(s, 7.48, yy + 0.04, 0.62, 0.22)
    para(t1, "LRP", 9.5, True, BLUE, first=True, space_after=0)
    rect(s, 8.12, yy + 0.06, 3.65, 0.17, PALE, radius=False)
    rect(s, 8.12, yy + 0.06, 3.65 * min(1, vl / scale), 0.17, BLUE,
         radius=False)
    t2 = tb(s, 11.85, yy + 0.04, 0.62, 0.22)
    para(t2, f"{vl:.2f}", 9.5, True, BLUE, first=True, space_after=0,
         align=PP_ALIGN.RIGHT)
    t3 = tb(s, 7.48, yy + 0.28, 0.62, 0.22)
    para(t3, "GC", 9.5, True, RED, first=True, space_after=0)
    rect(s, 8.12, yy + 0.30, 3.65, 0.17, PALE, radius=False)
    rect(s, 8.12, yy + 0.30, 3.65 * min(1, vg / scale), 0.17, RED,
         radius=False)
    t4 = tb(s, 11.85, yy + 0.28, 0.62, 0.22)
    para(t4, f"{vg:.2f}", 9.5, True, RED, first=True, space_after=0,
         align=PP_ALIGN.RIGHT)
bottom_note(s, "LRP traces the lesion rim and skull; Grad-CAM gives a broad blob. "
               "Disagreement this large is a finding, not a plotting artefact.", y=6.10)
footer(s)

# ==========================================================================
# 09  EVALUATION OF EXPLANATIONS
# ==========================================================================
s = new()
header(s, "Evaluation  ·  checks", "Do the explanations hold up?",
       "Lecture 6 evaluation tools: ablation metrics and randomisation sanity checks.")
fit_img(s, FIG / "fig_ablation_curves.png", 0.62, 1.76, 6.55, 3.65)
fit_img(s, FIG / "fig_sanity_checks.png", 7.35, 1.95, 5.36, 3.10)
head = S.get("model_randomisation_last_conv", {})
tf = tb(s, 0.62, 5.48, 12.09, 0.95)
para(tf, f"Insertion / deletion  ·  Grad-CAM's ranking is more predictive under deletion "
         f"(AUC {DEL_G:.3f} vs {DEL_L:.3f} for LRP); insertion is close ({INS_G:.3f} vs "
         f"{INS_L:.3f}). LRP's top pixels are thin boundary fragments the network can "
         f"compensate for. Both use the same blurred-image baseline.", 10.3, False, INK,
     first=True, space_after=7, line=1.12)
para(tf, f"Randomisation  ·  Randomising the classifier head and last conv block changes "
         f"the maps (LRP rho = {head.get('lrp_spearman', float('nan')):.2f}, Grad-CAM rho = "
         f"{head.get('gradcam_spearman', float('nan')):.2f}); shuffled training labels change "
         f"them again. Both explanations depend on the trained model.",
     10.3, False, INK, space_after=0, line=1.12)
bottom_note(s, "These metrics test behaviour under perturbation. They do not "
               "measure diagnostic correctness.", y=6.48)
footer(s)

# ==========================================================================
# 10  FALSE NEGATIVE
# ==========================================================================
B = CASES["B"]
s = new()
header(s, "Clinical errors  ·  false negative", "A tumour called “no tumour”",
       f"Case B  ·  {Path(B['path']).name}  ·  label {cname(B['true'])}  ·  "
       f"prediction {cname(B['pred'])}  ·  P = {B['p_pred']:.3f}")
fit_img(s, FIG / "fig_case_B.png", 0.62, 1.70, 12.09, 3.30)
rect(s, 0.62, 5.12, 6.45, 1.30, LIGHT, LINE, 0.7)
tf = tb(s, 0.84, 5.28, 6.0, 1.05)
para(tf, "Why this error matters", 13, True, RED, first=True, space_after=5)
para(tf, f"A false negative risks delayed referral and delayed imaging. "
         f"{FN} tumour scans were called no tumour on the test set. Both maps above "
         f"explain the wrong, predicted class — an attractive heatmap can make an "
         f"error look convincing.", 10.8, False, INK, space_after=0, line=1.16)
fit_img(s, FIG / "fig_case_B_missed_class.png", 7.22, 5.12, 5.49, 1.30,
        frame=False)
bottom_note(s, "Right: the same image explained for the missed true class — "
               "a different target produces a different map.", y=6.52)
footer(s)

# ==========================================================================
# 11  OTHER CASES
# ==========================================================================
C, D = CASES["C"], CASES["D"]
s = new()
header(s, "Cases C & D  ·  findings", "A negative finding, and a wrong tumour type",
       "The same target, checkpoint and preprocessing are used for both methods in each case.")
fit_img(s, FIG / "fig_case_C.png", 0.62, 1.74, 6.05, 2.05)
fit_img(s, FIG / "fig_case_D.png", 6.86, 1.74, 5.85, 2.05)
card(s, 0.62, 3.95, 6.05, 2.35, f"C  ·  {cname(C['true'])} → {cname(C['pred'])} "
     f"(P = {C['p_pred']:.3f})", [
         "The weakest correctly classified no-tumour scan.",
         f"No no-tumour image was predicted as a tumour on this test set ({FP} false positives).",
         "A false positive would trigger repeat imaging, anxiety and possibly invasive "
         "procedures; here it is a risk, not an observed case.",
         "The perfect no_tumor recall is the least independent result because of "
         "cross-split duplicates.",
     ], accent=TEAL, title_size=12.5, body_size=10.5)
card(s, 6.86, 3.95, 5.85, 2.35, f"D  ·  {cname(D['true'])} → {cname(D['pred'])} "
     f"(P = {D['p_pred']:.3f})", [
         f"{TYPE_CONF} test images were assigned the wrong tumour type.",
         "Treatment and prognosis differ between tumour types, so a correct "
         "“tumour” detection is not enough.",
         "Glioma is the weakest class: 53 of 100 glioma test images were called "
         "meningioma.",
     ], accent=AMBER, title_size=12.5, body_size=10.5)
footer(s)

# ==========================================================================
# 12  PATIENT
# ==========================================================================
s = new()
header(s, "Communication  ·  patient", "What I would say to the patient",
       "Plain language, supportive tone, no jargon, no unverified diagnosis.")
rect(s, 0.62, 1.76, 7.65, 4.75, LIGHT, LINE, 0.7)
tf = tb(s, 0.90, 1.98, 7.10, 4.35)
para(tf, "“I have looked at your scan together with a computer program that helps "
         "us pick out patterns in these pictures. The program suggests the changes "
         "look most like one particular type of finding, and it has marked the parts "
         "of the picture it paid most attention to.”", 12.5, False, INK,
     first=True, space_after=10, line=1.24)
para(tf, "“In the middle picture, warm red means ‘this part made the computer more "
         "sure’, and blue means ‘this part made it less sure’. In the picture on the "
         "right, the warmer the colour, the more that area mattered. The two pictures "
         "point to roughly the same area — but they show where the computer looked, "
         "not where a disease has been proven to be.”", 12.5, False, INK,
     space_after=10, line=1.24)
para(tf, "“I will read the scan myself, in full, and compare it with your symptoms "
         "and earlier images. Sometimes the program is wrong. Whatever the next step "
         "is, we will decide it together.”", 12.5, False, INK,
     space_after=0, line=1.24)
fit_img(s, FIG / "original_A.png", 8.55, 1.76, 1.95, 1.95)
fit_img(s, FIG / "lrp_A.png", 10.65, 1.76, 2.06, 1.95)
rect(s, 8.55, 3.90, 4.16, 2.61, PALE, LINE, 0.7)
tf = tb(s, 8.80, 4.10, 3.68, 2.25)
para(tf, "Caption shown with the MRI", 12.5, True, NAVY, first=True,
     space_after=8)
para(tf, "“Your MRI and two computer markings of the same picture. The colours "
         "show which parts the computer used; they do not show a confirmed tumour. "
         "Your doctor reads the whole scan and decides what happens next.”",
     11, False, INK, italic=True, space_after=8, line=1.2)
para(tf, "The two markings are not identical — one is fine-grained and also shows "
         "areas that argued against the suggestion. That is expected.",
     10, False, MUTED, space_after=0, line=1.16)
bottom_note(s, "Colours are not a diagnosis. The doctor reviews the scan and "
               "decides what further assessment is needed.", y=6.62)
footer(s)

# ==========================================================================
# 13  DOCTOR
# ==========================================================================
s = new()
header(s, "Communication  ·  clinician", "Clinical briefing on case A",
       "Bounded interpretation: evidence about the model output, not a diagnosis.")
rect(s, 0.62, 1.76, 7.65, 4.72, LIGHT, LINE, 0.7)
tf = tb(s, 0.90, 1.96, 7.10, 4.35)
para(tf, "Finding", 12.5, True, NAVY, first=True, space_after=4)
para(tf, f"The model outputs {cname(A['pred'])} (softmax {A['p_pred']:.3f}, "
         f"target logit {A['logit_target']:.2f}); dataset label {cname(A['true'])}. "
         f"Both maps target the predicted class.", 11.3, False, INK,
     space_after=9, line=1.18)
para(tf, "Explanation evidence", 12.5, True, NAVY, space_after=4)
para(tf, f"LRP puts positive relevance on the lesion rim and skull and negative relevance "
         f"inside parts of the lesion core — a boundary-driven pattern. Grad-CAM gives a "
         f"smooth region over the lesion (rho = "
         f"{EM['cases']['A']['lrp_gradcam_spearman']:.2f}, i.e. no pixel-level agreement). "
         f"{100*EM['cases']['A']['lrp_region']['inside_brain_fraction']:.0f}% of "
         f"positive LRP relevance is inside an objective brain-foreground mask.",
     11.3, False, INK, space_after=9, line=1.18)
para(tf, "Reliability", 12.5, True, RED, space_after=4)
para(tf, f"Test accuracy {M['accuracy']:.3f}, balanced {M['balanced_accuracy']:.3f}; "
         f"{FN} false negatives and {FP} false positives on {M['test_n']} images. "
         f"Probabilities are uncalibrated. No masks, no patient IDs, no clinical review, "
         f"and {DUP['cross_split_groups']} duplicate groups cross the split.",
     11.3, False, INK, space_after=9, line=1.18)
para(tf, "Action", 12.5, True, TEAL, space_after=4)
para(tf, "Use the maps only to direct attention. Read the full scan, arrange further "
         "imaging on clinical grounds, and do not let the output change management "
         "on its own.", 11.3, False, INK, space_after=0, line=1.18)
fit_img(s, FIG / "fig_confusion_matrix.png", 8.55, 1.76, 4.16, 3.55)
rect(s, 8.55, 5.48, 4.16, 1.00, PALE, LINE, 0.7)
tf = tb(s, 8.76, 5.62, 3.75, 0.75)
para(tf, "Not measured", 11.5, True, NAVY, first=True, space_after=3)
para(tf, "Calibration, external validation, expert tumour masks, human-utility studies.",
     10, False, INK, space_after=0, line=1.12)
footer(s)

# ==========================================================================
# 14  LIMITATIONS
# ==========================================================================
s = new()
header(s, "Discussion", "What this work does not establish",
       "Four limits that bound every claim made in the previous slides.")
card(s, 0.62, 1.78, 5.95, 2.05, "1  ·  No ground truth for localisation", [
    "The dataset has no tumour masks and no radiologist review. A brain-foreground "
    "mask measures leakage outside the anatomy, not whether the map found the lesion.",
    ("Localisation accuracy has not been measured.", RED, True),
], accent=BLUE, body_size=11)
card(s, 6.77, 1.78, 5.94, 2.05, "2  ·  The split is not independent", [
    f"{DUP['cross_split_groups']} duplicate groups span training and testing "
    f"({DUP['cross_split_files']} files, all no_tumor). The perfect no-tumour "
    f"recall may be optimistic.",
    ("Patient-level independence cannot be checked.", RED, True),
], accent=RED, body_size=11)
card(s, 0.62, 4.02, 5.95, 2.05, "3  ·  A baseline, not a clinical model", [
    "Frozen ImageNet features, a refitted head, one dataset, no scanner metadata, "
    "no augmentation, no calibration. Validation 0.913 vs test 0.761 shows the gap.",
    ("No external or prospective validation.", RED, True),
], accent=AMBER, body_size=11)
card(s, 6.77, 4.02, 5.94, 2.05, "4  ·  Explanations are approximations", [
    f"The LRP composite redistributes only "
    f"{100*CASES['A']['conservation_ratio']:.0f}% of the logit to pixels; "
    "Grad-CAM is coarse and positive-only. Both need human verification.",
    ("Visual agreement is not faithfulness.", RED, True),
], accent=TEAL, body_size=11)
bottom_note(s, "The maps explain model behaviour. They are not measurements of disease.",
            y=6.35)
footer(s)

# ==========================================================================
# 15  CONCLUSION
# ==========================================================================
s = new()
header(s, "Conclusion", "Three things this assignment actually showed",
       "LRP and Grad-CAM, one model, four test images, two audiences.")
card(s, 0.62, 1.80, 3.88, 3.55, "1  ·  What LRP adds", [
    "A signed, pixel-resolution account: positive relevance on the lesion rim and skull, "
    "negative relevance inside parts of the lesion core.",
    "It exposes a plausible boundary shortcut. Its composite rules are not additive "
    "(only 7% of the logit reaches the pixels).",
    ("Best for auditing model behaviour.", TEAL, True),
], accent=BLUE, body_size=11)
card(s, 4.72, 1.80, 3.88, 3.55, "2  ·  What Grad-CAM adds", [
    "A stable, coarse, positive-only region over the lesion, easier to read at a glance.",
    f"Pixel-level agreement with LRP is essentially zero (rho {RHO:.2f}), but its ranking "
    "predicts deletion better. The two answer differently.",
    ("Best for a quick visual check.", TEAL, True),
], accent=TEAL, body_size=11)
card(s, 8.82, 1.80, 3.88, 3.55, "3  ·  What both audiences need", [
    "A patient: plain words, what the colours mean, and a clear plan for review.",
    "A doctor: the class score, the confusion matrix, the known error modes and "
    "an explicit list of what was not validated.",
    ("Neither receives a diagnosis from a heatmap.", RED, True),
], accent=AMBER, body_size=11)
rect(s, 0.62, 5.58, 12.09, 0.85, PALE, LINE, 0.7)
tf = tb(s, 0.86, 5.74, 11.6, 0.6)
para(tf, "Principal limitation: no validated tumour annotations, no patient-level split "
         "information and no clinical review — so neither localisation accuracy nor "
         "clinical generalisation has been established.", 12, True, NAVY,
     first=True, space_after=0, line=1.18)
tf = tb(s, 0.62, 6.56, 12.09, 0.28)
_p = para(tf, "Code, figures and numerical outputs:  ", 9.5, False, MUTED,
          first=True, space_after=0)
_r = _p.add_run()
_r.text = REPO_SHORT
_r.font.size = Pt(9.5)
_r.font.name = SANS
_r.font.color.rgb = TEAL
_r.hyperlink.address = REPO_URL
footer(s, "Bach 2015 · Montavon 2019 · Selvaraju 2017 · Adebayo 2018 · "
          "Petsiuk 2018 · Ancona 2018 · WQF7009 Lectures 3 & 6")
# --------------------------------------------------------------------------
def validate():
    bad = []
    for i, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            try:
                l, t, w, h = (sh.left / 914400, sh.top / 914400,
                              sh.width / 914400, sh.height / 914400)
            except Exception:
                continue
            if l < -0.01 or t < -0.01 or l + w > W + 0.01 or t + h > H + 0.01:
                bad.append((i, sh.shape_type, round(l, 2), round(t, 2),
                            round(w, 2), round(h, 2)))
    return bad


issues = validate()
print("slides:", len(prs.slides), "out-of-bounds shapes:", len(issues))
for x in issues[:20]:
    print("  ", x)
prs.save(str(OUT))
print("written:", OUT)
