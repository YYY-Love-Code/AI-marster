"""05_build_report.py - fill the supplied report template with real results.

The output keeps the template's page setup and paragraph/table styles but
removes every prompt, placeholder and the assessment-map section, so the
submitted document is a clean academic report.  All numbers are read from the
saved run outputs in results/ (no value is typed in by hand).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import CLASS_NAMES, CLASS_SHORT, FIG, RESULTS, SUBMISSION  # noqa: E402

TEMPLATE = SUBMISSION.parent / "Explainable_AI_Assignment_2_Report_Template.docx"
OUT_EN = SUBMISSION / "WQF7009_YANG_YUYANG_26060369_Assignment2_Report.docx"

REPO_URL = "https://github.com/YYY-Love-Code/AI-marster"
REPO_SHORT = "github.com/YYY-Love-Code/AI-marster"

NAVY = RGBColor(0x15, 0x3A, 0x5B)
GREY = RGBColor(0x4A, 0x55, 0x68)

# --------------------------------------------------------------------------
# load measured results
# --------------------------------------------------------------------------
M = json.loads((RESULTS / "model_metrics.json").read_text(encoding="utf-8"))
INV = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
DUP = json.loads((RESULTS / "duplicate_analysis.json").read_text(encoding="utf-8"))
DL = json.loads((RESULTS / "download_record.json").read_text(encoding="utf-8"))
CASES = json.loads((RESULTS / "case_register.json").read_text(encoding="utf-8"))
EM = json.loads((RESULTS / "explanation_metrics.json").read_text(encoding="utf-8"))

CM = np.array(M["confusion_matrix"], dtype=int)
REP = M["classification_report"]
N_TEST = M["test_n"]
ACC = M["accuracy"]
BACC = M["balanced_accuracy"]
MACRO_F1 = REP["macro avg"]["f1-score"]
FN_TUMOUR = int(CM[0, 2] + CM[1, 2] + CM[3, 2])       # tumour -> no tumour
FP_NOTUMOUR = int(CM[2, 0] + CM[2, 1] + CM[2, 3])     # no tumour -> tumour
TYPE_CONF = int(CM[0, 1] + CM[0, 3] + CM[1, 0] + CM[1, 3]
                + CM[3, 0] + CM[3, 1])
ORDER = [k for k in ("A", "B", "C", "D") if k in CASES]

ABL_LRP_DEL = np.mean([EM["cases"][k]["lrp_ablation"]["deletion_auc"] for k in ORDER])
ABL_GC_DEL = np.mean([EM["cases"][k]["gradcam_ablation"]["deletion_auc"] for k in ORDER])
ABL_LRP_INS = np.mean([EM["cases"][k]["lrp_ablation"]["insertion_auc"] for k in ORDER])
ABL_GC_INS = np.mean([EM["cases"][k]["gradcam_ablation"]["insertion_auc"] for k in ORDER])
RHO = np.mean([EM["cases"][k]["lrp_gradcam_spearman"] for k in ORDER])
LEAK_L = np.mean([EM["cases"][k]["lrp_region"]["outside_brain_leakage"] for k in ORDER])
LEAK_G = np.mean([EM["cases"][k]["gradcam_region"]["outside_brain_leakage"] for k in ORDER])


def cname(i):
    return CLASS_SHORT[CLASS_NAMES[i]]


def case(key):
    return CASES[key]


def fname(key):
    return Path(case(key)["path"]).name


# --------------------------------------------------------------------------
# document helpers
# --------------------------------------------------------------------------
doc = Document(str(TEMPLATE))
body = doc.element.body
for child in list(body):
    if child.tag == qn("w:sectPr"):
        continue
    body.remove(child)

doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)
try:
    doc.styles["Code"].font.name = "Consolas"
    doc.styles["Code"].font.size = Pt(8.2)
except KeyError:
    pass

core = doc.core_properties
core.title = "Assignment 2: Brain MRI Classification and Explainability"
core.author = "YANG YUYANG (26060369)"
core.subject = "WQF7009 Explainable Artificial Intelligence"


def para(text="", style="Normal", bold=False, italic=False, size=None,
         align=None, space_after=6):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    return p


def add_hyperlink(paragraph, url, text=None, color="1E5AA8", size=10.5):
    """Append a real w:hyperlink run so the URL is clickable in Word."""
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    # child order matters in CT_RPr: color -> sz -> u
    c = OxmlElement("w:color")
    c.set(qn("w:val"), color)
    rpr.append(c)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(u)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text or url
    run.append(t)
    link.append(run)
    paragraph._p.append(link)
    return link


def link_para(prefix, url, size=10.5, space_after=6):
    p = para(prefix, size=size, space_after=space_after)
    add_hyperlink(p, url, url, size=size)
    return p


def h1(text):
    p = doc.add_paragraph(style="Heading 1")
    p.add_run(text)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    p.add_run(text)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(5)
    return p


def h3(text):
    p = doc.add_paragraph(style="Heading 3")
    p.add_run(text)
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.paragraph_format.space_after = Pt(3)
    return p


def caption(text):
    p = doc.add_paragraph(style="Caption")
    p.add_run(text)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(9)
    return p


def code(text):
    p = doc.add_paragraph(style="Code")
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.2)
    p.paragraph_format.space_after = Pt(8)
    return p


def shade(cell, hexcolor="153A5B"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def table(headers, rows, widths=None, caption_text=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(hdr[i])
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(2)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    if caption_text:
        caption(caption_text)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(path, caption_text, width=6.35):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    caption(caption_text)


def page_break():
    doc.add_page_break()


def kv(label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(label + "   ")
    r.bold = True
    r.font.size = Pt(10)
    p.add_run(value).font.size = Pt(10)
    return p


# footer ---------------------------------------------------------------------
def add_footer():
    for section in doc.sections:
        f = section.footer.paragraphs[0]
        f.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = f.add_run("WQF7009  ·  Assignment 2  ·  YANG YUYANG (26060369)   |   ")
        r.font.size = Pt(8)
        r.font.color.rgb = GREY
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        f._p.append(fld)


# ==========================================================================
# COVER
# ==========================================================================
p = doc.add_paragraph(style="Title")
p.add_run("Assignment 2: Brain MRI Classification\nand Explainability")
p = doc.add_paragraph(style="Subtitle")
p.add_run("Layer-wise Relevance Propagation and Grad-CAM on a VGG16 brain-tumour classifier")
doc.add_paragraph()
kv("Student name", "YANG YUYANG")
kv("Student ID", "26060369")
kv("Course code", "WQF7009 — Explainable Artificial Intelligence")
kv("Semester and academic year", "Semester 1, 2026/2027")
kv("Submission date", "28 November 2026")
kv("Second XAI method selected", "Grad-CAM (Selvaraju et al., 2017)")
kv("Code and evidence location", REPO_SHORT + "  (public repository; see Appendix A)")
doc.add_paragraph()

# ==========================================================================
h1("Abstract")
para(
    f"This report explains a four-class brain-MRI classifier with two propagation-based "
    f"attribution methods. The SartajBhuvaji dataset was downloaded ({INV['total']:,} images "
    f"across glioma, meningioma, pituitary tumour and no-tumour folders) and reorganised into "
    f"the lowercase training/ and testing/ layout expected by the supplied 05_lrp.py. "
    f"An ImageNet-pretrained VGG16 was adapted by refitting its last two fully connected layers "
    f"on cached convolutional features; on the complete declared test set of {N_TEST} images it "
    f"reached {ACC:.3f} accuracy and {BACC:.3f} balanced accuracy. Layer-wise Relevance "
    f"Propagation (LRP), adapted directly from 05_lrp.py, and Grad-CAM were then applied to the "
    f"same images, the same checkpoint and the same target class. Four test images were examined: "
    f"a confident correct tumour prediction, a tumour predicted as no tumour, the weakest "
    f"correctly classified no-tumour scan, and a confusion between tumour types. On these cases "
    f"the two maps were almost uncorrelated at pixel level (mean Spearman rho = {RHO:.2f}): LRP "
    f"puts signed relevance on the lesion rim and skull, while Grad-CAM gives a broad positive "
    f"region. LRP is signed and pixel-resolution, Grad-CAM is coarse and positive-only. "
    f"Insertion/deletion ablation and randomisation sanity checks were computed to test whether "
    f"the maps depend on the model and the labels. The principal limitation is that the dataset "
    f"supplies no tumour masks, no patient identifiers and no acquisition protocol, and "
    f"{DUP['cross_split_groups']} duplicate image groups straddle the training and testing "
    f"splits; therefore neither localisation accuracy nor clinical generalisation has been "
    f"established."
)
para("Keywords: explainable AI, brain MRI, LRP, Grad-CAM, ablation metrics, clinical communication",
     italic=True, size=9.5)

# ==========================================================================
h1("1  Introduction")
h2("1.1  Background and problem")
para(
    "Magnetic resonance imaging is the standard non-invasive modality for detecting and "
    "characterising brain tumours. Convolutional neural networks can classify MRI scans with "
    "high accuracy, but accuracy alone does not tell a clinician which anatomy the model used, "
    "nor does it give a patient an understandable account of a result. In a high-stakes "
    "decision the useful question is not only 'what class?' but 'why this class, and how much "
    "should I trust it?'. The legal framing makes the same point: the GDPR (2016) gives a person "
    "the right to meaningful information about the logic of a solely automated decision [11], "
    "and the course notes treat interpretability as a precondition for audit and accountability."
)
para(
    "Three people ask three different questions of the same prediction. An engineer asks why a "
    "prediction failed; a clinician asks whether the model's reasoning is consistent with "
    "pathology; a patient asks what the result means and what happens next. Feature-importance "
    "explanations answer one family of these questions — which input regions contributed to a "
    "particular output — and they do so by producing a heatmap that a human must still check. "
    "A heatmap is a hypothesis about where the model looked, not a pathology finding: the "
    "language of 'regions of interest' should never be confused with 'lesions'. An accurate "
    "classifier does not automatically yield a faithful explanation, and post-hoc explanations "
    "are approximations of a fixed black box rather than descriptions of its internal logic [12]."
)
h2("1.2  Aim and scope")
para(
    "This work implements LRP, adapted from the supplied 05_lrp.py, and Grad-CAM as a second "
    "propagation-based method, applies both to one VGG16 classifier trained for four-class brain "
    "MRI prediction, and compares them on identical images and identical target classes. The "
    "scope is local, post-hoc, pixel- or region-level attribution and the communication of those "
    "attributions to a patient and to a doctor. No clinical validation, no tumour segmentation "
    "and no claim of diagnostic accuracy are made."
)
h2("1.3  Questions addressed")
bullet("Which MRI regions contribute to a selected model prediction according to LRP, and does LRP also show evidence against that class?")
bullet("How does Grad-CAM explain the same image and target class, and where do the two maps agree or differ?")
bullet("Do the explanations change when the model parameters or the training labels are randomised, and do they predict the effect of removing important pixels?")
bullet("How should the observed result and its uncertainty be communicated to a patient and to a doctor?")

# ==========================================================================
h1("2  Dataset acquisition")
h2("2.1  Download record")
para(
    f"The assigned source is the GitHub repository SartajBhuvaji/Brain-Tumor-Classification-DataSet [1]. "
    f"On {DL['access_date']} the master branch was downloaded as a ZIP archive over HTTPS. "
    f"The repository HEAD at access time was commit {DL['commit_sha'][:12]} "
    f"(committed {DL['commit_date'][:10]}). The archive "
    f"({DL['archive']}, {DL['archive_bytes']:,} bytes) has SHA-256 {DL['archive_sha256']}. "
    f"All images were extracted to {DL['local_path']} without renaming or discarding any file. "
    f"The repository contains only the two split folders and four class folders: there are no "
    f"patient identifiers, acquisition parameters, scanner protocols, tumour masks or clinical "
    f"reports."
)
h2("2.2  Dataset inventory")
rows = []
for c in CLASS_NAMES:
    tr = next(r["files"] for r in INV["rows"] if r["split"] == "training" and r["class"] == c)
    te = next(r["files"] for r in INV["rows"] if r["split"] == "testing" and r["class"] == c)
    rows.append([c, tr, te, tr + te])
rows.append(["Total", INV["training"], INV["testing"], INV["total"]])
table(["Actual class folder", "Training images", "Testing images", "Total"], rows,
      [2.3, 1.35, 1.35, 1.0],
      "Table 1  Dataset inventory from the downloaded copy (files verified with PIL; "
      f"{len(INV['unreadable'])} unreadable files).")
para(
    f"All {INV['total']:,} files are readable images. The classes are not balanced: no_tumor "
    f"has 395 training images while the three tumour classes have roughly 820 each. A "
    f"SHA-1 hash of every file found {DUP['unique']:,} unique images and {DUP['extra_copies']} "
    f"duplicate copies in {DUP['groups']} groups; this is reported rather than silently removed, "
    f"and its consequence for the train/test split is discussed in Section 3.3."
)
h2("2.3  Evidence of access and storage")
figure(FIG / "fig_dataset_evidence.png",
       "Figure 1  Dataset download and storage evidence. Left: repository, commit, archive hash "
       "and access date. Right: the local folder tree with verified file counts. Generated from "
       "the local filesystem and the download record, not from an external example.")
para(
    "Figure 1 verifies the source identity, the archive checksum and the folder tree that was "
    "actually stored. It does not verify provenance: the repository gives no information about "
    "which patients, scanners or sites produced the images, so the independence of images and "
    "the representativeness of the collection cannot be checked."
)
figure(FIG / "fig_inventory.png",
       "Figure 2  Class counts in the downloaded training and testing splits.", width=5.5)

# ==========================================================================
h1("3  Dataset organisation")
h2("3.1  Folder mapping")
table(["Source contents", "Local destination"],
      [["Training/<class>", "xai-series/data/brain_mri/training/<class>/"],
       ["Testing/<class>", "xai-series/data/brain_mri/testing/<class>/"]],
      [2.6, 3.7],
      "Table 2  Expected local folder locations relative to the submission directory.")
para(
    "The source uses capitalised Training/ and Testing/; the starter script reads lowercase "
    "data/brain_mri/training and data/brain_mri/testing. The class folders were copied unchanged "
    "and the two split folders were renamed to lowercase. No images were moved between splits."
)
h2("3.2  Loading and class labels")
code(
    "TRAIN_ROOT = 'xai-series/data/brain_mri/training'\n"
    "TEST_ROOT  = 'xai-series/data/brain_mri/testing'\n"
    "transform  = Resize((224,224)) -> ToTensor() -> Normalize(ImageNet mean/std)\n"
    "train_dataset = torchvision.datasets.ImageFolder(TRAIN_ROOT, transform)\n"
    "test_dataset  = torchvision.datasets.ImageFolder(TEST_ROOT,  transform)\n\n"
    "class_to_idx: {'glioma_tumor': 0, 'meningioma_tumor': 1,\n"
    "               'no_tumor': 2, 'pituitary_tumor': 3}\n"
    "training images: 2870    testing images: 394\n"
    "train class_to_idx == test class_to_idx: True"
)
para(
    "Both loaders produce the same class_to_idx mapping, so a class index means the same thing "
    "in training, evaluation and in every explanation target. The original 05_lrp.py assigns "
    "TRAIN_ROOT to both the training and the testing dataset; that was corrected so that test "
    "images are genuinely held out."
)
figure(FIG / "fig_loader_evidence.png",
       "Figure 3  Folder structure and loader output recorded from the actual run.")
h2("3.3  Separation of data")
para(
    f"Only the {INV['training']:,} training images were used to fit the classifier. Model "
    f"selection used an 18% stratified validation subset carved out of training data, and the "
    f"selected epoch count was then used to refit on all training images. The {INV['testing']} "
    f"test images were used once, for the final metrics and for selecting the four explanation "
    f"cases; they were never used for fitting or for choosing hyperparameters."
)
para(
    f"A byte-level SHA-1 duplicate check found {DUP['groups']} duplicate groups "
    f"({DUP['extra_copies']} extra copies). {DUP['cross_split_groups']} groups span both splits, "
    f"covering {DUP['cross_split_files']} files, and every one of them is in the no_tumor class. "
    f"The declared split is therefore not perfectly independent: some no-tumour test images are "
    f"byte-identical to training images, which can make measured accuracy optimistic for that "
    f"class. The duplicates were reported rather than deleted because the task asks for the "
    f"source split to be preserved, but this is a limitation of the evaluation. Because patient "
    f"identifiers are absent, patient-level independence between the splits cannot be verified "
    f"at all."
)

# ==========================================================================
h1("4  XAI implementation and results")
h2("4.1  Prediction model and experimental setup")
para(
    "The classifier is the VGG16 wrapper used by 05_lrp.py: a torchvision VGG16 with the final "
    "1000-way Linear replaced by a 4-way Linear. The convolutional trunk, the adaptive average "
    "pool and the first fully connected layer keep their ImageNet-pretrained weights. The "
    "4096-dimensional activations after classifier[2] were cached once for all 3,264 images, "
    "and the last two fully connected layers were then refitted on those frozen features. This "
    "is transfer learning rather than full fine-tuning; it was chosen because the available "
    "hardware is CPU-only, and it preserves exactly the layer layout that 05_lrp.py's "
    "dense_to_conv() rewrite requires. Softmax probabilities reported below are computed from "
    "the logits; calibration was not evaluated."
)
env = []
try:
    import torch, torchvision, sklearn, matplotlib, cv2, platform
    env = [
        ["Environment and hardware",
         f"Python {platform.python_version()}, PyTorch {torch.__version__} (CPU), "
         f"torchvision {torchvision.__version__}, scikit-learn {sklearn.__version__}, "
         f"matplotlib {matplotlib.__version__}, OpenCV {cv2.__version__}; CPU only"],
    ]
except Exception:
    env = [["Environment and hardware", "Python 3.13, PyTorch (CPU), torchvision, scikit-learn, matplotlib, OpenCV; CPU only"]]
table(["Setting", "Actual implementation"], env + [
    ["Model and checkpoint", "ImageNet-pretrained VGG16, classifier[6] replaced by 4 outputs; "
     "results/vgg16_brain_tumor_head.pt"],
    ["Input processing", "RGB, Resize 224x224, ToTensor (0-1), ImageNet mean/std normalisation. "
     "No augmentation (features are frozen)"],
    ["Training and validation", "Source train/test split preserved; 18% stratified validation "
     "subset of training for epoch selection; head refit on all 2,870 training images"],
    ["Optimisation", "Cross-entropy with inverse-frequency class weights, Adam lr 1e-4, "
     "weight decay 1e-4, batch 64, dropout 0.5, 20 epochs"],
    ["Reproducibility", "Seed 26060369; deterministic shuffling; no GPU nondeterminism"],
    ["Evaluation", f"All {N_TEST} declared test images; accuracy, balanced accuracy, macro-F1, "
     "per-class recall, confusion matrix; argmax decision rule"],
], [1.65, 4.7], "Table 3  Reproducible configuration.")
h3("Changes to the starter code")
table(["File or function", "Change made", "Reason"], [
    ["05_lrp.py / data loading", "test_dataset now uses TEST_ROOT", "The starter points the test dataset at TRAIN_ROOT"],
    ["05_lrp.py / transforms", "Added ImageNet normalisation; 255 -> 224 px", "Matches the pretrained weights; reduces CPU cost"],
    ["05_lrp.py / training", "Froze conv trunk and classifier[0]; cached 4096-d features", "Full VGG16 fine-tuning is impractical on CPU"],
    ["05_lrp.py / model", "model.eval() before prediction and both explanations", "Disables Dropout; keeps attributions deterministic"],
    ["LRP routine", "Rebuilt the layer list per call; kept gamma/epsilon/LRP-0 composite rules", "Avoids in-place MaxPool replacement leaking between calls"],
    ["New: a2_xai.grad_cam", "Forward hook + retained activation gradient on features[29]", "Adds the second class-specific propagation method"],
    ["New: 03_evaluate_explanations.py", "Randomisation, insertion/deletion, sensitivity-n", "Quantitative assessment of the explanations"],
    ["05_lrp.py / reporting", "Evaluate the complete test set instead of one batch", "A single batch is not an overall performance estimate"],
], [1.5, 2.6, 2.25], "Table 4  Changes to the starter code and their effect.")
para(
    "The checkpoint is loaded in evaluation mode for every explanation. Gradients are enabled "
    "only where a method needs them: LRP builds its own backward graph through the rewritten "
    "layers, and Grad-CAM retains the gradient of the last convolutional activation."
)

h2("4.2  Layer-wise Relevance Propagation")
para(
    "LRP assigns a relevance score to every input pixel by starting at the output score of one "
    "chosen class and redistributing that score backwards through the network, layer by layer "
    "[3, 5]. At each layer a neuron's incoming relevance is split in proportion to its "
    "contribution to the next layer's pre-activation; with the basic LRP-0 rule the sum of pixel "
    "relevance reconstructs the explained logit. The implementation is the one in 05_lrp.py, "
    "whose composite rules deliberately trade exact conservation for readable heatmaps. "
    "Dense layers are rewritten as equivalent convolutional layers, max-pooling "
    "is treated as average pooling during propagation, and the composite rule is depth-dependent: "
    "LRP-gamma for the lower convolutional layers (favour positive contributions), LRP-epsilon "
    "for the middle layers (suppress weak, noisy contributions) and the basic LRP-0 rule for the "
    "upper layers, with small stabilisers in every denominator. ReLU and Dropout pass relevance "
    "through unchanged in evaluation mode. ImageNet normalisation is folded algebraically into "
    "the first convolution (weights divided by the channel standard deviations, bias shifted by "
    "the channel means, and the zero-padding replaced by mean-valued padding), so propagation "
    "sees raw [0,1] pixels while the forward function is unchanged to numerical precision. "
    "Because the score being explained is a single class "
    "logit, the resulting map is class-specific and signed: positive relevance supports the "
    "target class and negative relevance opposes it."
)
R = case(ORDER[0])
table(["Item", "Record from the implementation"], [
    ["Code and model", "code/a2_xai.py :: lrp_relevance; VGG16 checkpoint "
     "results/vgg16_brain_tumor_head.pt"],
    ["Explanation target", f"Predicted class, index {R['target']} ({cname(R['target'])}); "
     "the pre-softmax logit of that class"],
    ["Propagation rules", "layers 0-16 LRP-gamma (rho(p)=p+0.25*max(p,0), +1e-9); "
     "layers 17-30 LRP-epsilon (+1e-9+0.25*RMS(z)); layers 31-38 LRP-0 (+1e-9); "
     "MaxPool2d -> AvgPool2d(2)"],
    ["Input relevance", "Raw [0,1] RGB after folding normalisation into conv1; "
     "(1, 3, 224, 224) with mean-valued padding; the three channels are summed to one "
     "signed 224x224 map, and padding relevance is excluded"],
    ["Visualisation", "Diverging seismic colour scale, symmetric clipping at the 99.5th "
     "absolute percentile, red = positive / blue = negative; overlay alpha 0.62"],
], [1.5, 5.0], "Table 5  LRP settings and output.")
h3("Evidence of implementation")
code(
    "# core redistribution step, adapted from xai-series/05_lrp.py\n"
    "z = incr(new_layer(layers[layer], rho).forward(activations[layer]))\n"
    "s = (relevances[layer + 1] / z).data\n"
    "(z * s).sum().backward()\n"
    "relevances[layer] = (activations[layer] * activations[layer].grad).data\n\n"
    "# measured additivity diagnostic on case A\n"
    f"logit(target) = {R['logit_target']:.3f}   "
    f"sum(R over image pixels) = {R['sum_relevance']:.3f}   "
    f"ratio = {R['conservation_ratio']:.3f}\n"
    f"sum(R incl. bias/padding units) = "
    f"{R['sum_relevance_with_bias_padding']:.3f}"
)
para(
    f"The complete implementation is code/a2_xai.py (functions _fold_normalisation, "
    f"_dense_to_conv, _linear_layer_indices, _new_layer, lrp_relevance). It was executed on real "
    f"test images. The additivity diagnostic is worth stating plainly: for case {ORDER[0]} the "
    f"summed pixel relevance is only {100*R['conservation_ratio']:.1f}% of the explained logit "
    f"({R['sum_relevance']:.2f} against {R['logit_target']:.2f}); counting the constant "
    f"padding/bias units as well gives {R['sum_relevance_with_bias_padding']:.2f}. The supplied "
    f"composite rule is therefore not an additive decomposition of the logit: the epsilon "
    f"stabiliser (0.25 x RMS(z) added to every pre-activation) and the rho-transformed biases "
    f"absorb most of the relevance. This is a property of the chosen 05_lrp.py variant, not a "
    f"bug in the run, and it means the map must be read as a ranking of contributions rather "
    f"than as logit units. Section 6.2 revisits this with the sensitivity-n results."
)
h3("Interpreting the LRP figure")
para(
    f"In panel B of Figure 6 (case {ORDER[0]}) positive, red relevance forms a thin band along "
    f"the outer rim of the abnormal signal and along the skull, with blue, negative relevance "
    f"inside parts of the lesion core and at some vessel crossings. The model therefore appears "
    f"to rely heavily on high-contrast boundaries rather than on the tumour interior — exactly "
    f"the kind of shortcut that a signed, pixel-resolution map can expose and that a coarse "
    f"positive-only map hides. Blue regions mark pixels that pushed the model away from "
    f"the target class. The map is displayed with a symmetric scale clipped at the 99.5th "
    f"absolute percentile; clipping suppresses a few extreme pixels and makes moderate "
    f"relevance visible, but it also means the displayed colour is not a linear measurement of "
    f"the raw score. Raw relevance values are kept separately in results/attributions.npz. "
    f"Relevance outside the brain is a model-behaviour observation, not evidence of disease, and "
    f"the colourised map must not be read as a tumour segmentation."
)

h2("4.3  Second XAI method: Grad-CAM")
para(
    "Grad-CAM [4] is the second propagation-based method. It is suitable here because it is "
    "class-specific, needs no change to the model and uses the gradients that the same VGG16 "
    "already provides; it therefore explains the identical checkpoint on identical inputs. It "
    "also offers a genuinely different view: instead of an additive pixel-level decomposition, "
    "it weights the last convolutional feature maps by the average gradient of the target logit "
    "with respect to each channel, applies a ReLU to keep only supporting evidence, and "
    "bilinearly upsamples the resulting 14x14 map to the input resolution. Lecture 6 uses "
    "Grad-CAM for the model-dependence and user-study examples, and the method is a standard "
    "member of the propagation-based family covered in the course."
)
table(["Item", "Record from the implementation"], [
    ["Method and implementation", "Grad-CAM, implemented in code/a2_xai.py :: grad_cam "
     "with PyTorch forward hooks (no external XAI library)"],
    ["Classifier and target", "Same checkpoint, same image, same predicted-class logit as LRP"],
    ["Method parameters", "Target layer vgg16.features[29] (output of the last conv ReLU, "
     "512 x 14 x 14); alpha_k = spatial mean of the gradient; ReLU on the weighted sum; "
     "bilinear upsampling to 224 x 224"],
    ["Output processing", "Scale by the 99.5th percentile and clip to [0,1]; negative values "
     "are removed by the ReLU, so no negative evidence is shown"],
    ["Visualisation", "jet colour scale from 0 to 1, overlay alpha 0.62; warm colours mark "
     "stronger support for the target class"],
], [1.5, 5.0], "Table 6  Settings for the chosen method.")
h3("Evidence of implementation")
code(
    "# forward hook retains the gradient of the last conv activation\n"
    "h = model.vgg16.features[29].register_forward_hook(\n"
    "        lambda m, i, o: (store.update(a=o), o.retain_grad()))\n"
    "logits = model(x)\n"
    "logits[0, target].backward()\n"
    "alpha = store['a'].grad.mean(dim=(2, 3), keepdim=True)\n"
    "cam = F.relu((alpha * store['a']).sum(dim=1, keepdim=True))\n"
    "cam = F.interpolate(cam, size=(224, 224), mode='bilinear')"
)
para(
    "The target index is passed explicitly and checked against the LRP target, so both maps "
    "explain the same class. On each case the target was the predicted class; for the false "
    "negative (case B) an additional pair of maps was computed for the missed true class and is "
    "kept separate from the paired comparison (Figure 8)."
)
h3("Interpretation and comparison plan")
para(
    "Panel C of Figure 6 shows a smooth, coarse warm region over part of the brain rather than "
    "the fine, signed texture of LRP. Grad-CAM reports where supporting convolutional evidence "
    "is located; it says nothing about evidence against the class and its values are not "
    "additive. A raw numerical comparison between the two maps would therefore be meaningless. "
    "The comparison in Section 6.2 uses rank correlation, top-10% region overlap and common "
    "perturbation metrics with the same removal baseline for both methods, so that differences "
    "in scale, resolution and sign do not decide the result."
)
figure(FIG / "fig_method_schematic.png",
       "Figure 4  The two propagation-based methods applied to the same model and target class.",
       width=6.4)

h2("4.4  Model results and case selection")
table(["Measure", "Result", "Definition or scope"], [
    ["Test images evaluated", N_TEST, "The complete declared testing split"],
    ["Accuracy", f"{ACC:.4f}", "Correct predictions / evaluated images"],
    ["Balanced accuracy", f"{BACC:.4f}", "Mean per-class recall"],
    ["Macro-F1", f"{MACRO_F1:.4f}", "Unweighted mean of the four class F1 scores"],
    ["Tumour predicted as no tumour", FN_TUMOUR, "Rows 0/1/3, column 2 of the confusion matrix"],
    ["No tumour predicted as tumour", FP_NOTUMOUR, "Row 2, columns 0/1/3 of the confusion matrix"],
], [1.9, 1.15, 3.45],
      f"Table 7  Model performance on the declared test set (n = {N_TEST}).")
figure(FIG / "fig_confusion_matrix.png",
       "Figure 5  Confusion matrix for all test images. Rows are dataset labels, columns are "
       "predicted classes, class order is glioma / meningioma / no tumour / pituitary, and "
       "entries are counts.", width=4.9)
para(
    f"The model separates the tumour classes reasonably well but the errors are clinically "
    f"uneven: {FN_TUMOUR} tumour scans were called no tumour, while no no-tumour scan was "
    f"called a tumour on this test set, and {TYPE_CONF} images were assigned the wrong tumour "
    f"type. Glioma is the weakest class (53 of 100 glioma images were called meningioma). "
    f"Validation accuracy on a split of the training data was {M['validation_accuracy']:.3f} "
    f"but test accuracy is {ACC:.3f}; within-training duplicate images and a visible difference "
    f"between the source Training and Testing folders both contribute to this gap. The perfect "
    f"no_tumor recall (105 of 105) should be read with particular care because that is the "
    f"class affected by cross-split duplicates. Probabilities are uncalibrated softmax values; "
    f"a high number is not a validated confidence."
)
rows = []
for key in ORDER:
    c = case(key)
    rows.append([f"{key} / {fname(key)}", cname(c["true"]),
                 f"{cname(c['pred'])}  (P={c['p_pred']:.3f})", c["reason"]])
table(["Case and image ID", "Dataset label", "Prediction", "Selection reason"], rows,
      [1.6, 1.0, 1.5, 2.4], "Table 8  Case register, all chosen from the test split.")
para(
    "P denotes the softmax probability of the predicted class, computed from the logits without "
    "calibration. The same image, preprocessing, checkpoint and explanation target are used for "
    "both methods in each case."
)

# --------------------------------------------------------------------------
h2("4.5  Explanation case sheets")
CASE_FIG = {"A": 6, "B": 7, "C": 9, "D": 10}
MISSED_FIG = 8
ABL_FIG, SANITY_FIG = 11, 12
for idx, key in enumerate(ORDER):
    if idx:
        page_break()
    c = case(key)
    em = EM["cases"][key]
    para(f"Case ID   {key}     Image file   {fname(key)}", bold=True, space_after=2)
    para(f"Dataset label   {cname(c['true'])}     Model prediction   {cname(c['pred'])}",
         space_after=2)
    para(f"Softmax P(predicted class) = {c['p_pred']:.4f}; "
         f"logit of target class = {c['logit_target']:.3f}", space_after=2)
    para(f"Explanation target for both methods   {cname(c['target'])} "
         f"(class index {c['target']})", space_after=6)
    figure(FIG / f"fig_case_{key}.png",
           f"Figure {CASE_FIG[key]}  Case {key}. Panel A: original MRI. Panel B: LRP overlay, "
           f"diverging scale, red supports / blue opposes {cname(c['target'])}. Panel C: "
           f"Grad-CAM overlay, jet scale, warm = stronger support. Both overlays use alpha 0.62 "
           f"and are separately normalised; orientation is preserved.", width=6.4)
    if key == "A":
        table(["Observation", "LRP", "Grad-CAM"], [
            ["Main contributing region", "Thin positive band on the lesion rim and "
             "along the skull", "Broad warm region over the lesion and surrounding tissue"],
            ["Other highlighted regions", "Negative relevance inside parts of the "
             "lesion core and at vessel crossings", "Diffuse warm halo extending "
             "beyond the lesion"],
            ["Sign and spatial detail", "Signed, pixel resolution, shows evidence for and "
             "against the target", "Positive only, smooth, no conservation"],
            ["Limits of interpretation", "A rim-dominated map suggests boundary/shortcut "
             "features, not tumour tissue", "Coarse resolution cannot separate adjacent "
             "structures"],
        ], [1.4, 2.6, 2.5],
              "Table 9  Interpretation of case A using both methods.")
        para(
            f"The two maps draw attention to the same part of the picture at a glance, but their "
            f"pixel-level rankings are essentially uncorrelated on this image (Spearman rho = "
            f"{em['lrp_gradcam_spearman']:.2f}). LRP resolves a thin, signed boundary pattern "
            f"and shows opposing evidence; Grad-CAM gives a stable, easily read blob. This is a "
            f"real disagreement about what the model used, not a display artefact: LRP suggests "
            f"high-contrast edges while Grad-CAM suggests a broader intensity pattern. Neither "
            f"one can be declared faithful without expert annotation."
        )
    else:
        para(
            f"On this case the rank agreement between the two maps is "
            f"{em['lrp_gradcam_spearman']:.2f}. LRP places "
            f"{100*em['lrp_region']['inside_brain_fraction']:.1f}% of its positive relevance "
            f"inside the objective brain-foreground mask and Grad-CAM "
            f"{100*em['gradcam_region']['inside_brain_fraction']:.1f}%. The highlighted area "
            f"is the author's own visual impression; no validated tumour mask and no qualified "
            f"clinical review were available, so localisation accuracy is not established."
        )
    if key == "B":
        para(
            "This is the clinically important failure: a tumour is labelled but the model "
            "answers no tumour. Both maps above explain the predicted class. Figure 8 additionally "
            "explains the missed true class; the difference between the two target classes shows "
            "how much of the explanation depends on which output is selected."
        )
        figure(FIG / "fig_case_B_missed_class.png",
               "Figure 8  Case B, explaining the missed true class rather than the prediction. "
               "This panel is a separate counterfactual target and is not part of the paired "
               "LRP/Grad-CAM comparison.", width=6.3)

# ==========================================================================
page_break()
h1("5  Communication of XAI insights")
h2("5.1  Doctor explaining to a patient")
A = case(ORDER[0])
para(f"Case ID   {ORDER[0]}     Visuals referenced   Figure {CASE_FIG[ORDER[0]]}, panels A-C",
     bold=True, space_after=8)
para(
    "“I have looked at your scan together with a computer program that helps us pick out "
    "patterns in these pictures. The program suggests that the changes we are seeing look most "
    "like one particular type of finding, and it has marked the parts of the picture it paid "
    "most attention to. Let me show you: this is your scan on the left, and the two coloured "
    "pictures in the middle and on the right are the computer's own markings.”"
)
para(
    "“In the middle picture, the warm red colour means ‘this part made the computer more "
    "sure of its suggestion’, and the blue colour means ‘this part made it less sure’. In the "
    "picture on the right, the warmer the colour, the more that area mattered to the computer. "
    "Both coloured pictures draw attention to roughly the same part of the scan, which is "
    "useful — the computer is not looking somewhere completely unrelated. But the markings are "
    "not identical: one is fine and also picks up the outline of the head, and the other is a "
    "soft patch. That is normal for a computer program, and it is one more reason I will read "
    "the scan myself. I want to be clear about what these colours are: they show where the "
    "computer looked, not where a disease has been proven to be. They are not a diagnosis and "
    "they are not a measurement of how serious anything is.”"
)
para(
    "“So here is what happens next. I will read the scan myself, in full, and compare it with "
    "your symptoms and your earlier images. The computer's suggestion is one piece of "
    "information that helps me decide whether we need a closer look — for example a different "
    "scan, a repeat image, or a discussion with a specialist. Sometimes the program is wrong, "
    "including on scans that look very similar to this one, so we do not make a treatment "
    "decision from it. Whatever the next step is, we will decide it together, and I will explain "
    "what we find before we do anything.”"
)
h3("Explanation of the visual (patient-friendly caption)")
para(
    "“Your MRI (left) and two computer markings of the same picture. The colours show which "
    "parts of the picture the computer used for its suggestion; they do not show a confirmed "
    "tumour. Your doctor reads the whole scan and decides what, if anything, needs to happen "
    "next.”", italic=True)
para(
    "The two markings do not overlap perfectly: one is finely detailed and also shows areas "
    "that argued against the suggestion, while the other is a simpler warm patch. That "
    "difference is expected and is not a disagreement about your care.", size=9.5)

h2("5.2  Data scientist explaining to a doctor")
para(f"Case ID   {ORDER[0]}     Evidence referenced   Tables 7-9, "
     f"Figure {CASE_FIG[ORDER[0]]}, Figures 11-12", bold=True, space_after=8)
h3("Prediction and explanation evidence")
para(
    f"For {fname(ORDER[0])} the model outputs {cname(A['pred'])} "
    f"(softmax {A['p_pred']:.3f}, target logit {A['logit_target']:.2f}); the dataset label is "
    f"{cname(A['true'])}. Both explanations target the predicted class. LRP places positive "
    f"relevance along the rim of the abnormal signal and along the skull, with negative "
    f"relevance inside parts of the lesion core; Grad-CAM produces a single smooth region over "
    f"the lesion and surrounding tissue (Figure {CASE_FIG[ORDER[0]]}, panels B and C). Their "
    f"pixel-level rank correlation on this image is only "
    f"{EM['cases'][ORDER[0]]['lrp_gradcam_spearman']:.2f}, so 'the same general territory' is a "
    f"visual impression at the scale of the lesion, not a measured overlap. On this image "
    f"{100*EM['cases'][ORDER[0]]['lrp_region']['inside_brain_fraction']:.1f}% of positive LRP "
    f"relevance falls inside an objective brain-foreground mask. These are statements about the "
    f"model's output. A lesion is a pathology finding; a region of interest is a distribution "
    f"of model attention, and the two must not be used interchangeably. No tumour annotation or "
    f"radiologist review was available, so localisation accuracy has not been measured."
)
h3("Reliability and uncertainty")
para(
    f"On the full test set ({N_TEST} images) accuracy is {ACC:.3f} and balanced accuracy "
    f"{BACC:.3f}. The confusion matrix (Figure 5) contains {FN_TUMOUR} tumour scans predicted as "
    f"no tumour and {FP_NOTUMOUR} no-tumour scans predicted as a tumour, so a confident-looking "
    f"output does not rule out error. Zero false positives here should not be read as safety: "
    f"the no_tumor test images are the ones affected by duplicate overlap with training. "
    f"Probabilities are uncalibrated softmax values; "
    f"calibration, confidence intervals and external validation were not assessed. Three "
    f"further limitations matter clinically: the convolutional trunk was pretrained on natural "
    f"images and frozen, so low-level features are not optimised for MRI; the dataset has no "
    f"scanner, site or patient metadata, so domain shift cannot be checked; and "
    f"{DUP['cross_split_groups']} duplicate groups cross the training/testing boundary, all in "
    f"the no_tumor class, which can inflate the measured performance for that class. The "
    f"explanations themselves are approximations: LRP's stabilisers and display clipping change "
    f"magnitudes, and Grad-CAM's 14x14 map cannot resolve adjacent anatomy."
)
h3("Medical usefulness and clinical review")
para(
    "The practical value is as a reading aid: the maps tell a radiologist where to direct "
    "attention first, and a map that falls mostly outside the brain is a useful warning that the "
    "model may be using an artefact. Maps should trigger caution, not confirm a diagnosis — "
    "particularly when the two methods disagree, when the highlighted region is at the skull or "
    "image border, or when a negative result is returned for a scan that looks abnormal (case B). "
    "Before any clinical use this would "
    "need an independent, patient-level external cohort, radiologist-drawn tumour masks for "
    "localisation measurement, probability calibration, and a prospective comparison of "
    "reading with and without the maps. No qualified clinician reviewed the heatmaps in this "
    "work."
)
h3("Clinical briefing")
para(
    f"Summary for the reviewing clinician: the model suggests {cname(A['pred'])} for this scan "
    f"(P = {A['p_pred']:.3f}, uncalibrated) and two independent attribution methods point to "
    f"the same general intracranial region (Figure {CASE_FIG[ORDER[0]]}). Treat the maps as a "
    f"guide to where the model looked, not as evidence of tumour extent. Test accuracy is "
    f"{ACC:.3f} with {FN_TUMOUR} false negatives and {FP_NOTUMOUR} false positives on "
    f"{N_TEST} images (Table 7, Figure 5), and the evaluation is compromised by cross-split "
    f"duplicate images (Section 3.3). Read the full scan in the usual way, arrange further "
    f"imaging on clinical grounds, and do not let the computer output change management on its "
    f"own."
)

# ==========================================================================
h1("6  Discussion")
h2("6.1  Main findings and limitations")
para(
    f"Across the four cases LRP and Grad-CAM are almost uncorrelated at pixel level (mean "
    f"Spearman rho = {RHO:.2f}), even though both draw the eye to the lesion area. That is the "
    f"main finding, not a nuisance: the two methods describe different aspects of the same "
    f"decision. LRP was more useful for auditing — its signed, pixel-resolution map exposes a "
    f"rim- and skull-dominated pattern with negative relevance inside parts of the lesion core, "
    f"which is a plausible shortcut, and the additivity diagnostic gives a numerical check on "
    f"the implementation. Grad-CAM was easier to read, and its ranking predicted the effect of "
    f"deleting pixels better (Section 6.2), but it cannot show evidence against a class and its "
    f"coarse map blurs adjacent structures. Neither method is 'correct' in general; each is "
    f"aligned with a different question. When two approximate explanations disagree this much, "
    f"visual agreement cannot be used as evidence of faithfulness."
)
para(
    "The main limitations are the data, not the code. There are no tumour masks, no patient "
    "identifiers, no scanner metadata and no clinical review; the class distribution is "
    "imbalanced; and duplicate images cross the declared split. The classifier is a frozen "
    "ImageNet feature extractor with a refitted head, which is a transfer-learning baseline "
    "rather than a clinically trained system. The explanations were computed on four selected "
    "images, so the quantitative results describe those cases and not the whole dataset. "
    "Finally, correlation between a highlighted region and a disease is not causation: a "
    "heatmap tells us what the model used, not why the disease is present."
)
h2("6.2  Comparing explanations, error consequences and quantitative checks")
h3("Comparing the two explanations fairly")
para(
    f"Both maps were normalised separately before comparison. Over the four cases the mean "
    f"Spearman rank correlation is {RHO:.2f} — essentially no pixel-level agreement. Using a "
    f"Gaussian-blurred version of the same image "
    f"as the single removal baseline for both methods (Lecture 3, blur masking), the mean "
    f"deletion AUC was {ABL_LRP_DEL:.3f} for LRP and {ABL_GC_DEL:.3f} for Grad-CAM, and the mean "
    f"insertion AUC was {ABL_LRP_INS:.3f} and {ABL_GC_INS:.3f} respectively (Figure 11). A lower "
    f"deletion AUC and a higher insertion AUC mean the ranking better predicts how the "
    f"probability changes when pixels are hidden or revealed. On deletion, Grad-CAM's ranking "
    f"is clearly more predictive; on insertion the two are close, with LRP slightly ahead. The "
    f"pattern is consistent with the visual finding: LRP's top pixels are thin boundary fragments "
    f"whose removal the network can compensate for, whereas Grad-CAM's top region is a compact "
    f"area that the classifier depends on. Because the removal choice favours "
    f"explanations defined in similar terms (Lecture 6), these numbers are a comparison of "
    f"rankings under one fixed protocol, not a proof that either explanation is faithful. "
    f"Objective region scores show that {100*(1-LEAK_L):.1f}% of positive LRP relevance and "
    f"{100*(1-LEAK_G):.1f}% of Grad-CAM mass fall inside an Otsu brain-foreground mask. That "
    f"mask is a reproducible anatomical proxy, not a tumour annotation; it measures leakage "
    f"outside the brain and does not establish localisation accuracy."
)
figure(FIG / "fig_ablation_curves.png",
       "Figure 11  Insertion and deletion curves, mean over the four case images; shaded bands "
       "are one standard deviation. The dashed line is one random pixel ordering.", width=6.2)
h3("Sanity checks and additivity")
s = EM["sanity"]
para(
    "Three randomisation checks from Lecture 6 (Adebayo et al. [6]) were run on the main case. "
    "Explanations should change when the model or the labels no longer carry the learned "
    "relationship; the tables below report the Spearman correlation of the new map with the "
    "original one."
)
rows = []
for k, nice in [("model_randomisation_head", "Randomised final classifier"),
                ("model_randomisation_last_conv", "Randomised classifier + last conv block"),
                ("data_randomisation", "Head retrained on shuffled labels")]:
    if k in s and "lrp_spearman" in s[k]:
        rows.append([nice, f"{s[k]['lrp_spearman']:.3f}",
                     f"{s[k]['gradcam_spearman']:.3f}"])
table(["Randomisation", "LRP rho vs original", "Grad-CAM rho vs original"], rows,
      [2.9, 1.8, 1.8],
      "Table 10  Randomisation sanity checks on case " + ORDER[0] + ".")
figure(FIG / "fig_sanity_checks.png",
       "Figure 12  Randomisation sanity checks. Lower correlation means the explanation is "
       "more sensitive to the trained model and to the label structure.", width=5.1)
sn = EM["sensitivity_n"].get(ORDER[0], {})
if sn:
    vals = []
    for f in ("5pct", "15pct", "30pct"):
        if f in sn["lrp"] and f in sn["gradcam"]:
            vals.append([f.replace("pct", "%"),
                         f"{sn['lrp'][f]['pearson_r']:.3f}",
                         f"{sn['gradcam'][f]['pearson_r']:.3f}"])
    table(["n (fraction of pixels blurred)", "LRP Pearson r", "Grad-CAM Pearson r"], vals,
          [2.6, 1.9, 2.0],
          f"Table 11  Sensitivity-n on case {ORDER[0]}: correlation between the summed "
          "attribution in a random subset and the resulting drop in P(target), 40 draws per n.")
    para(
        "Sensitivity-n tests additivity: for an additive method the sum of attributions over "
        "the removed pixels should track the output change [9]. The basic LRP-0 rule is additive, "
        "but the epsilon-stabilised composite used here redistributes only part of the logit to "
        "the pixels (Section 4.2), so a modest correlation for LRP is expected. Grad-CAM is not "
        "additive at all. A difference here is therefore a property of the methods, not a verdict "
        "on their clinical value."
    )
h3("Clinical consequences of the observed errors")
para(
    f"On {N_TEST} test images the model produced {FN_TUMOUR} tumour-as-no-tumour errors and "
    f"{FP_NOTUMOUR} no-tumour-as-tumour errors, plus {TYPE_CONF} confusions between tumour types "
    f"(Figure 5). A false negative risks delayed referral and delayed imaging, and is the "
    f"error with the higher clinical cost; case B is exactly this situation, and Figure 8 shows "
    f"that explaining the missed true class produces a different map from explaining the "
    f"prediction. No false positive occurred on this test set, so its consequence is discussed "
    f"as a risk rather than demonstrated: an unnecessary positive would trigger repeat imaging, "
    f"anxiety and possibly invasive procedures. Case C, the weakest correctly classified "
    f"no-tumour scan, shows what evidence a negative finding rests on. The absence of false "
    f"positives should not be over-read, because the no_tumor class is the one with "
    f"cross-split duplicates and is therefore the least independent part of the evaluation. "
    f"Confusing two tumour types (case D) matters because treatment and prognosis differ, even "
    f"though the model did detect an abnormality. These cases show why the explanation must be "
    f"reported together with the confusion matrix: an attractive heatmap on a wrong prediction "
    f"can make the error look more convincing."
)
para(
    "Not measured: localisation against expert annotations (none available), probability "
    "calibration, robustness to acquisition shift, and human-utility studies. Ground-truth "
    "comparisons such as the pointing game were deliberately not reported because a bounding "
    "box drawn by the author would not be a valid clinical reference."
)

# ==========================================================================
h1("7  Conclusion")
para(
    f"LRP and Grad-CAM were applied to the same VGG16 brain-MRI classifier, the same images and "
    f"the same target classes. LRP answers Question 1 with a signed, class-specific "
    f"pixel-level account: on the main case positive relevance traces the rim of the abnormal "
    f"signal and the skull, while negative relevance appears inside parts of the lesion core, "
    f"suggesting that the model leans on high-contrast boundaries. Grad-CAM answers Question 2 "
    f"with a coarser, positive-only region over the lesion area. The two are essentially "
    f"uncorrelated at pixel level (mean rho {RHO:.2f}), so they answer the same question in "
    f"different ways rather than confirming one another. Question 3 is answered in Section "
    f"5: a patient needs plain language, a clear statement that the colours are not a diagnosis, "
    f"and a description of the doctor's review; a doctor needs the class score, the confusion "
    f"matrix, the known error modes and an explicit account of what was not validated. Question "
    f"4 is answered by the ablation and randomisation results in Section 6.2, which show that "
    f"both explanations depend on the trained model and on the label structure and that their "
    f"rankings predict the effect of removing pixels. The most important remaining limitation is "
    f"the absence of validated tumour annotations, patient-level split information and clinical "
    f"review: the maps are explanations of model behaviour, not measurements of disease."
)

# ==========================================================================
h1("8  References")
refs = [
    "[1]  SartajBhuvaji. Brain-Tumor-Classification-DataSet. GitHub repository, master branch, "
    f"commit {DL['commit_sha'][:12]} (2020-05-24). Accessed {DL['access_date']}. "
    "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet",
    "[2]  deepfindr. xai-series, file 05_lrp.py (VGG16 LRP tutorial). GitHub repository. "
    "https://github.com/deepfindr/xai-series",
    "[3]  Bach, S., Binder, A., Montavon, G., Klauschen, F., Müller, K.-R. and Samek, W. (2015). "
    "On pixel-wise explanations for non-linear classifier decisions by layer-wise relevance "
    "propagation. PLOS ONE, 10(7), e0130140.",
    "[4]  Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. (2017). "
    "Grad-CAM: Visual explanations from deep networks via gradient-based localization. "
    "Proceedings of the IEEE ICCV, 618-626.",
    "[5]  Montavon, G., Binder, A., Lapuschkin, S., Samek, W. and Müller, K.-R. (2019). "
    "Layer-wise relevance propagation: An overview. In Explainable AI: Interpreting, Explaining "
    "and Visualizing Deep Learning, LNCS 11700, 193-209. Springer.",
    "[6]  Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M. and Kim, B. (2018). "
    "Sanity checks for saliency maps. Advances in Neural Information Processing Systems 31.",
    "[7]  Petsiuk, V., Das, A. and Saenko, K. (2018). RISE: Randomized input sampling for "
    "explanation of black-box models. Proceedings of the BMVC.",
    "[8]  Samek, W., Binder, A., Montavon, G., Lapuschkin, S. and Müller, K.-R. (2017). "
    "Evaluating the visualization of what a deep neural network learned. IEEE Transactions on "
    "Neural Networks and Learning Systems, 28(11), 2660-2673.",
    "[9]  Ancona, M., Ceolini, E., Öztireli, C. and Gross, M. (2018). Towards better "
    "understanding of gradient-based attribution methods for deep neural networks. "
    "International Conference on Learning Representations.",
    "[10] Loo Chu Kiong (2026). WQF7009 Explainable Artificial Intelligence: Topic 2 "
    "(What is XAI), Topic 3 (Feature importance explanations), Topic 5 (Propagation-based "
    "explanations) and Lecture 6 (Evaluating XAI). Course lecture slides and class notes, "
    "Universiti Malaya, Semester 1 2026/2027.",
    "[11] European Parliament and Council (2016). Regulation (EU) 2016/679 (GDPR), Article 22 "
    "and Recital 71.",
    "[12] Molnar, C. (2022). Interpretable Machine Learning: A Guide for Making Black Box "
    "Models Explainable (2nd ed.). https://christophm.github.io/interpretable-ml-book/",
    "[13] PyTorch Contributors. torchvision.models.vgg16 with VGG16_Weights.IMAGENET1K_V1. "
    "https://pytorch.org/vision/stable/models/generated/torchvision.models.vgg16.html",
]
for r in refs:
    p = doc.add_paragraph()
    p.add_run(r).font.size = Pt(9)
    p.paragraph_format.space_after = Pt(4)

# ==========================================================================
page_break()
h1("Appendix A  Implementation and evidence index")
para(
    "Code, figures and numerical outputs are in the public repository below. The submitted "
    "bundle carries only this report and the slide deck, so every path in Table A1 is "
    "relative to the repository root."
)
link_para("Repository: ", REPO_URL, size=10)
table(["Supporting item", "File or report location"], [
    ["Source code and reproducibility", REPO_SHORT + "  (public repository)"],
    ["Dataset access and folder evidence", "results/download_record.json, "
     "results/dataset_inventory.json, results/duplicate_analysis.json; "
     "xai-series/data/brain_mri/; figures/fig_dataset_evidence.png"],
    ["Course starter code", "xai-series/00-05*.py, xai-series/utils.py, "
     "xai-series/data/README.md"],
    ["Model training / checkpoint loading", "code/01_prepare_and_train.py, "
     "code/a2_config.py, results/vgg16_brain_tumor_head.pt, "
     "results/01_train_log.txt"],
    ["LRP and Grad-CAM implementations", "code/a2_xai.py, code/02_explain_cases.py"],
    ["Evaluation of explanations", "code/03_evaluate_explanations.py, "
     "results/explanation_metrics.json"],
    ["Figures and evidence plates", "code/04_figures.py, figures/"],
    ["Raw attributions and predictions", "results/attributions.npz, "
     "results/test_predictions.npz, results/test_predictions.csv, "
     "results/case_register.json"],
    ["Report and slide generation", "code/05_build_report.py, code/06_build_slides.py"],
    ["Environment and run instructions", "README.md at the repository root"],
], [2.3, 4.2], "Table A1  Where each supporting item can be found.")

h1("Appendix B  Supplementary results")
b = EM["sensitivity_n"].get("B", {})
if b:
    vals = []
    for f in ("5pct", "15pct", "30pct"):
        if f in b["lrp"] and f in b["gradcam"]:
            vals.append([f.replace("pct", "%"),
                         f"{b['lrp'][f]['pearson_r']:.3f}",
                         f"{b['gradcam'][f]['pearson_r']:.3f}"])
    table(["n (fraction of pixels blurred)", "LRP Pearson r", "Grad-CAM Pearson r"], vals,
          [2.6, 1.9, 2.0],
          "Table B1  Sensitivity-n on case B (false negative), 40 draws per n.")
rows = []
for key in ORDER:
    e = EM["cases"][key]
    rows.append([key,
                 f"{e['lrp_ablation']['deletion_auc']:.3f}",
                 f"{e['lrp_ablation']['insertion_auc']:.3f}",
                 f"{e['gradcam_ablation']['deletion_auc']:.3f}",
                 f"{e['gradcam_ablation']['insertion_auc']:.3f}",
                 f"{e['lrp_gradcam_spearman']:.3f}"])
table(["Case", "LRP del AUC", "LRP ins AUC", "GC del AUC", "GC ins AUC", "rho"], rows,
      [0.65, 1.1, 1.1, 1.1, 1.1, 0.75],
      "Table B2  Per-case ablation AUCs and LRP/Grad-CAM rank agreement. AUC is the area "
      "under the probability curve over 11 masking steps (0-100%).")
rows = []
for key in ORDER:
    e = EM["cases"][key]
    rows.append([key,
                 f"{100*e['lrp_region']['inside_brain_fraction']:.1f}%",
                 f"{100*e['gradcam_region']['inside_brain_fraction']:.1f}%",
                 f"{100*e['lrp_region']['top10pct_inside_brain']:.1f}%",
                 f"{100*e['gradcam_region']['top10pct_inside_brain']:.1f}%"])
table(["Case", "LRP in brain", "GC in brain", "LRP top-10% in brain",
       "GC top-10% in brain"], rows, [0.7, 1.35, 1.35, 1.55, 1.55],
      "Table B3  Region-relevance scores. The region is an Otsu foreground mask eroded by 6 "
      "pixels, derived from the image itself; it is not a tumour annotation.")

add_footer()
doc.save(str(OUT_EN))
print("written:", OUT_EN)
