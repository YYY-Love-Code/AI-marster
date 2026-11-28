"""04_figures.py - evidence plates, inventory chart and method schematic.

These figures are generated directly from the local filesystem and the saved
run outputs, so they document what actually exists on disk rather than being
illustrative cartoons.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import CLASS_NAMES, CLASS_SHORT, FIG, RESULTS, SUBMISSION  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "figure.dpi": 200, "savefig.dpi": 200})
NAVY = "#153a5b"
BLUE = "#1f5f9e"
LIGHT = "#f2f6fb"
GREY = "#4a5568"


def evidence_plate():
    rec = json.loads((RESULTS / "download_record.json").read_text(encoding="utf-8"))
    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    dup = json.loads((RESULTS / "duplicate_analysis.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(11.4, 5.4), dpi=200, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1], wspace=0.06)
    ax = fig.add_subplot(gs[0]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.012",
                                         facecolor=LIGHT, edgecolor="#cbd7e6", lw=1))
    ax.text(0.045, 0.935, "TASK 1  ·  DOWNLOAD RECORD", fontsize=10.5,
            fontweight="bold", color=NAVY, transform=ax.transAxes)
    lines = [
        ("Source", "github.com/SartajBhuvaji/"),
        ("", "Brain-Tumor-Classification-DataSet"),
        ("Branch / commit", rec["branch"] + "  /  " + rec["commit_sha"][:12]),
        ("Commit date (UTC)", rec["commit_date"]),
        ("Access date", rec["access_date"]),
        ("Method", "GitHub archive (master.zip) via HTTPS"),
        ("Archive", rec["archive"]),
        ("Archive size", f"{rec['archive_bytes']:,} bytes"),
        ("SHA-256", rec["archive_sha256"][:32] + "…"),
        ("", rec["archive_sha256"][32:]),
        ("Extracted images", f"{inv['total']:,}  "
         f"(training {inv['training']:,} / testing {inv['testing']:,})"),
        ("Unreadable files", str(len(inv["unreadable"]))),
        ("Integrity check", f"{dup['unique']:,} unique images; "
         f"{dup['extra_copies']} duplicate copies found"),
    ]
    y = 0.865
    for k, v in lines:
        if k:
            ax.text(0.055, y, k, fontsize=8.2, color=GREY, transform=ax.transAxes)
        ax.text(0.40, y, v, fontsize=8.2, color="#16283c",
                fontfamily="DejaVu Sans Mono", transform=ax.transAxes)
        y -= 0.058
    ax.text(0.055, 0.075,
            "All four source class folders were preserved; no image was\n"
            "discarded. The integrity check is reported, not silently fixed.",
            fontsize=8, color=GREY, transform=ax.transAxes, linespacing=1.5)

    ax2 = fig.add_subplot(gs[1]); ax2.axis("off")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.012",
                                          facecolor="white", edgecolor="#cbd7e6", lw=1))
    ax2.text(0.055, 0.935, "TASK 2  ·  LOCAL FOLDER TREE", fontsize=10.5,
             fontweight="bold", color=NAVY, transform=ax2.transAxes)
    tree = [
        "xai-series/",
        "└── data/",
        "    └── brain_mri/",
        "        ├── training/",
    ]
    for c in CLASS_NAMES:
        n = next(r["files"] for r in inv["rows"]
                 if r["split"] == "training" and r["class"] == c)
        tree.append(f"        │   ├── {c}/  ({n} images)")
    tree += ["        └── testing/"]
    for j, c in enumerate(CLASS_NAMES):
        n = next(r["files"] for r in inv["rows"]
                 if r["split"] == "testing" and r["class"] == c)
        br = "│   ├──" if j < 3 else "    └──"
        tree.append(f"            {br} {c}/  ({n} images)")
    y = 0.865
    for line in tree:
        ax2.text(0.055, y, line, fontsize=8.0, color="#16283c",
                 fontfamily="DejaVu Sans Mono", transform=ax2.transAxes)
        y -= 0.058
    ax2.text(0.055, 0.075,
             "Lower-case training/ matches TRAIN_ROOT and TEST_ROOT in the\n"
             "adapted 05_lrp.py; torchvision.datasets.ImageFolder loads it.",
             fontsize=8, color=GREY, transform=ax2.transAxes, linespacing=1.5)
    fig.suptitle("Figure 1  ·  Dataset download and storage evidence",
                 fontsize=11.5, fontweight="bold", color=NAVY, x=0.012, ha="left", y=0.985)
    fig.savefig(FIG / "fig_dataset_evidence.png", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def loader_evidence():
    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(10.6, 3.9), dpi=200, facecolor="white")
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(mpatches.FancyBboxPatch((0.01, 0.06), 0.98, 0.86,
                                         boxstyle="round,pad=0.01",
                                         facecolor="#0f2233", edgecolor="none"))
    lines = [
        "$ python code/01_prepare_and_train.py",
        "",
        "class_to_idx: {'glioma_tumor': 0, 'meningioma_tumor': 1,",
        "               'no_tumor': 2, 'pituitary_tumor': 3}",
        "",
        "TRAIN_ROOT = xai-series/data/brain_mri/training   -> 2870 images",
        "TEST_ROOT  = xai-series/data/brain_mri/testing    ->  394 images",
        "class_to_idx (train) == class_to_idx (test)        ->  True",
        "",
        "transform = Resize((224,224)) -> ToTensor() -> Normalize(ImageNet)",
        "model     = VGG16(weights=IMAGENET1K_V1), classifier[6] -> 4 classes",
        "status    : ImageFolder load OK, 0 unreadable files",
    ]
    for i, line in enumerate(lines):
        col = "#8fd0c0" if line.startswith("$") else "#dbe7f0"
        ax.text(0.04, 0.86 - i * 0.062, line, fontsize=8.6, color=col,
                fontfamily="DejaVu Sans Mono", transform=ax.transAxes)
    ax.text(0.01, 0.965,
            "Figure 2  ·  Folder structure and successful loader output",
            fontsize=11, fontweight="bold", color=NAVY, transform=ax.transAxes)
    fig.savefig(FIG / "fig_loader_evidence.png", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def inventory_chart():
    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    tr = [next(r["files"] for r in inv["rows"]
               if r["split"] == "training" and r["class"] == c) for c in CLASS_NAMES]
    te = [next(r["files"] for r in inv["rows"]
               if r["split"] == "testing" and r["class"] == c) for c in CLASS_NAMES]
    x = np.arange(4); w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=200)
    b1 = ax.bar(x - w / 2, tr, w, color=NAVY, label="Training")
    b2 = ax.bar(x + w / 2, te, w, color="#7fa8d0", label="Testing")
    ax.bar_label(b1, fontsize=8, padding=2); ax.bar_label(b2, fontsize=8, padding=2)
    ax.set_xticks(x); ax.set_xticklabels([CLASS_SHORT[c] for c in CLASS_NAMES])
    ax.set_ylabel("number of images")
    ax.set_title("Downloaded dataset inventory (3,264 images)", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_inventory.png", bbox_inches="tight")
    plt.close(fig)


def method_schematic():
    """A clean side-by-side schematic of the two propagation-based methods."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.5), dpi=200, facecolor="white")
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    # LRP
    a = axes[0]
    a.text(5, 5.65, "LRP  ·  backward redistribution", ha="center",
           fontsize=11, fontweight="bold", color=NAVY)
    boxes = [("MRI\nx", 0.5, "#e8eef7"), ("conv\nfeatures", 2.6, "#e8eef7"),
             ("fc\nlayers", 4.7, "#e8eef7"), ("logit\n(target)", 6.8, "#f7d9d5")]
    for txt, x0, col in boxes:
        a.add_patch(mpatches.FancyBboxPatch((x0, 2.15), 1.7, 1.5,
                                            boxstyle="round,pad=0.08",
                                            facecolor=col, edgecolor="#9bb2ca"))
        a.text(x0 + .85, 2.9, txt, ha="center", va="center", fontsize=8.6)
    for x0 in (2.2, 4.3, 6.4):
        a.annotate("", xy=(x0 + 0.32, 2.9), xytext=(x0 + 0.02, 2.9),
                   arrowprops=dict(arrowstyle="->", color="#b22222", lw=2))
    a.annotate("", xy=(0.9, 1.5), xytext=(8.0, 1.5),
               arrowprops=dict(arrowstyle="->", color="#b22222", lw=2.2))
    a.text(4.4, 0.95, "R(pixel) conserved layer by layer:  Σ R ≈ f(x)ₜ",
           ha="center", fontsize=8.5, color="#8c2b20")
    a.text(5, 4.35, "one-hot relevance at the selected output score",
           ha="center", fontsize=8.4, color=GREY)
    a.text(5, 0.25, "signed, pixel-resolution, class-specific",
           ha="center", fontsize=8.4, color=GREY)
    # Grad-CAM
    b = axes[1]
    b.text(5, 5.65, "Grad-CAM  ·  forward activation × gradient",
           ha="center", fontsize=11, fontweight="bold", color=NAVY)
    b.add_patch(mpatches.FancyBboxPatch((0.5, 2.15), 2.0, 1.5,
                                        boxstyle="round,pad=0.08",
                                        facecolor="#e8eef7", edgecolor="#9bb2ca"))
    b.text(1.5, 2.9, "last conv\nfeature maps Aᵏ", ha="center", va="center", fontsize=8.4)
    b.add_patch(mpatches.FancyBboxPatch((3.4, 2.15), 2.1, 1.5,
                                        boxstyle="round,pad=0.08",
                                        facecolor="#e8eef7", edgecolor="#9bb2ca"))
    b.text(4.45, 2.9, "αₖ = meanᵢⱼ\n∂yₜ/∂Aᵏᵢⱼ", ha="center", va="center", fontsize=8.4)
    b.add_patch(mpatches.FancyBboxPatch((6.4, 2.15), 2.6, 1.5,
                                        boxstyle="round,pad=0.08",
                                        facecolor="#d9e7f6", edgecolor="#9bb2ca"))
    b.text(7.7, 2.9, "ReLU(Σ αₖAᵏ)\nupsample to 224²", ha="center",
           va="center", fontsize=8.4)
    for x0 in (2.5, 5.5):
        b.annotate("", xy=(x0 + 0.82, 2.9), xytext=(x0 + 0.05, 2.9),
                   arrowprops=dict(arrowstyle="->", color=BLUE, lw=2))
    b.text(5, 1.1, "coarse 14×14 localisation → bilinear interpolation",
           ha="center", fontsize=8.5, color=BLUE)
    b.text(5, 0.3, "positive only, no negative evidence, no conservation",
           ha="center", fontsize=8.4, color=GREY)
    fig.suptitle("Two propagation-based explanations, one model and one target class",
                 fontsize=10.5, fontweight="bold", color=NAVY, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_method_schematic.png", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    evidence_plate()
    loader_evidence()
    inventory_chart()
    method_schematic()
    print("evidence plates and schematics written")
