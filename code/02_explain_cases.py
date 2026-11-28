"""02_explain_cases.py - choose explanation cases and produce all heatmaps.

Case register (chosen only from the declared TEST set):
  A  confident, correct tumour case          -> main patient/doctor case
  B  tumour predicted as "no tumour" (FN)   -> clinical false-negative consequence
  C  no-tumour scan with the weakest margin  -> evidence behind a negative
     finding, and the false-positive risk when that evidence is wrong
  D  confusion between two tumour types     -> sub-type uncertainty

For every case both LRP and Grad-CAM explain the SAME target class (the
predicted class).  For case B an additional pair explains the missed true
class, which is kept clearly separate from the four paired comparisons.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import (  # noqa: E402
    CLASS_NAMES, CLASS_SHORT, FIG, IMAGE_SIZE, RESULTS, SUBMISSION,
    TUMOUR_IDX,
)
from a2_xai import (  # noqa: E402
    LAST_DIAG, grad_cam, load_image, load_model, lrp_relevance, signed_display,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 200,
    "savefig.dpi": 200,
})


# --------------------------------------------------------------------------
def pick_cases():
    d = np.load(RESULTS / "test_predictions.npz", allow_pickle=True)
    paths, labels, preds, probs = d["paths"], d["labels"], d["preds"], d["probs"]
    rec = []
    for i in range(len(labels)):
        rec.append({"i": int(i), "path": str(paths[i]),
                    "true": int(labels[i]), "pred": int(preds[i]),
                    "conf": float(probs[i].max()),
                    "p_pred": float(probs[i, preds[i]]),
                    "p_true": float(probs[i, labels[i]])})
    T = set(TUMOUR_IDX)

    def choose(pred_fn, n=1):
        cand = sorted([r for r in rec if pred_fn(r)],
                      key=lambda r: -r["conf"])
        return cand[:n]

    A = choose(lambda r: r["true"] in T and r["pred"] == r["true"])
    B = choose(lambda r: r["true"] in T and r["pred"] == 2)
    # No no_tumor image was predicted as a tumour on this test set, so case C
    # is the weakest correctly classified negative instead of a fabricated FP.
    C = sorted([r for r in rec if r["true"] == 2 and r["pred"] == 2],
               key=lambda r: r["conf"])[:1]
    D = choose(lambda r: r["true"] in T and r["pred"] in T
               and r["pred"] != r["true"])
    out = {}
    for key, cands, reason in [
        ("A", A, "Confident, correctly classified tumour; main communication case"),
        ("B", B, "Tumour predicted as no tumour (false negative); clinical consequence"),
        ("C", C, "Weakest correctly classified no-tumour scan; evidence for a negative "
                "finding (no false positive occurred on this test set)"),
        ("D", D, "Confusion between two tumour types; sub-type uncertainty"),
    ]:
        if not cands:
            print(f"WARNING: no candidate for case {key}")
            continue
        r = dict(cands[0]); r["reason"] = reason
        out[key] = r
        print(f"  case {key}: {r['path']}  true={CLASS_NAMES[r['true']]} "
              f"pred={CLASS_NAMES[r['pred']]} conf={r['conf']:.4f}", flush=True)
    return out


def overlay(ax, rgb, values, cmap, signed, alpha=0.62, vmin=None, vmax=None):
    ax.imshow(rgb)
    if signed:
        v = signed_display(values)
        lo, hi = -1.0, 1.0
    else:
        v = np.clip(values, 0, 1)
        lo, hi = 0.0, 1.0
    cm = plt.get_cmap(cmap)
    rgba = cm(Normalize(lo, hi, clip=True)(v))
    if signed:
        # gamma < 1 makes moderate relevance visible without changing its sign
        rgba[..., 3] = np.clip(np.abs(v) ** 0.75, 0, 1) * alpha
    else:
        # suppress the low-value wash so the underlying MRI stays readable
        rgba[..., 3] = np.clip(((v - 0.12) / 0.88) ** 1.3, 0, 1) * alpha
    ax.imshow(rgba)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_frame_on(True)
    for s in ax.spines.values():
        s.set_color("#c8d0da"); s.set_linewidth(0.7)
    return v


def colourbar(fig, ax, cmap, signed, label):
    import matplotlib.cm as mcm
    norm = Normalize(-1, 1) if signed else Normalize(0, 1)
    sm = mcm.ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03,
                      ticks=([-1, 0, 1] if signed else [0, 0.5, 1]))
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(label, fontsize=7.5)


def case_figure(key, meta, rgb, R, cam, extra=None):
    """3 aligned panels (A/B/C); optional 4th row shows the missed true class."""
    nrows = 2 if extra else 1
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.75 if not extra else 4.1),
                             dpi=200)
    titles = ["A  Original MRI", "B  LRP overlay (signed)",
              "C  Grad-CAM overlay (positive only)"]
    axes[0].imshow(rgb); axes[0].set_title(titles[0], fontweight="bold")
    overlay(axes[1], rgb, R, "seismic", True)
    axes[1].set_title(titles[1], fontweight="bold")
    overlay(axes[2], rgb, cam, "jet", False)
    axes[2].set_title(titles[2], fontweight="bold")
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color("#c8d0da"); s.set_linewidth(0.7)
    colourbar(fig, axes[1], "seismic", True, "negative  0  positive relevance")
    colourbar(fig, axes[2], "jet", False, "0  ......  high support")
    t = (f"Case {key} | {Path(meta['path']).name} | label: "
         f"{CLASS_SHORT[CLASS_NAMES[meta['true']]]} | predicted: "
         f"{CLASS_SHORT[CLASS_NAMES[meta['pred']]]} | "
         f"P(predicted) = {meta['p_pred']:.3f} | "
         f"target for both maps: {CLASS_SHORT[CLASS_NAMES[meta['pred']]]}")
    fig.suptitle(t, fontsize=9.2, fontweight="bold", y=0.99)
    fig.text(0.5, 0.012,
             "LRP: diverging seismic, red supports / blue opposes the target; "
             "Grad-CAM: jet, ReLU keeps only supporting evidence. "
             "Both maps are model attributions, not tumour segmentations.",
             ha="center", fontsize=7.4, color="#4a5568")
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    out = FIG / f"fig_case_{key}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main():
    print("== Selecting cases ==", flush=True)
    cases = pick_cases()
    (RESULTS / "case_register.json").write_text(json.dumps(cases, indent=2),
                                                 encoding="utf-8")
    print("== Loading model ==", flush=True)
    model = load_model()

    store = {}
    for key, meta in cases.items():
        print(f"== Explaining case {key} ==", flush=True)
        x, rgb = load_image(meta["path"])
        target = meta["pred"]
        R, t_lrp, logits = lrp_relevance(model, x, target=target)
        cam, t_cam, _ = grad_cam(model, x, target=target)
        assert t_lrp == t_cam == target
        # conservation diagnostic: sum of pixel relevance vs the target logit
        conservation = float(R.sum())
        print(f"   logit(target)={logits[target]:.4f}  "
              f"sum(R)={conservation:.4f}  ratio={conservation/logits[target]:.3f}",
              flush=True)
        store[f"{key}_R"] = R
        store[f"{key}_cam"] = cam
        meta.update({"target": target, "logit_target": float(logits[target]),
                     "sum_relevance": conservation,
                     "conservation_ratio": float(conservation / logits[target]),
                     "sum_relevance_with_bias_padding":
                         LAST_DIAG["sum_all_pixels_including_bias_padding"],
                     "rgb": None})
        fig = case_figure(key, meta, rgb, R, cam)
        print(f"   figure -> {fig.name}", flush=True)

        # individual overlays for the appendix / slides
        fig2, ax = plt.subplots(figsize=(3.4, 3.4), dpi=200)
        overlay(ax, rgb, R, "seismic", True); ax.set_title(f"Case {key} - LRP", fontweight="bold")
        fig2.tight_layout(); fig2.savefig(FIG / f"lrp_{key}.png", bbox_inches="tight")
        plt.close(fig2)
        fig3, ax = plt.subplots(figsize=(3.4, 3.4), dpi=200)
        overlay(ax, rgb, cam, "jet", False); ax.set_title(f"Case {key} - Grad-CAM", fontweight="bold")
        fig3.tight_layout(); fig3.savefig(FIG / f"gradcam_{key}.png", bbox_inches="tight")
        plt.close(fig3)
        Image.fromarray(rgb).save(FIG / f"original_{key}.png")

        # For the false negative: also explain the class the model MISSED.
        if key == "B" and meta["true"] != meta["pred"]:
            R2, _, _ = lrp_relevance(model, x, target=meta["true"])
            cam2, _, _ = grad_cam(model, x, target=meta["true"])
            store["B_R_true"] = R2; store["B_cam_true"] = cam2
            fig4, axes = plt.subplots(1, 3, figsize=(11.4, 3.75), dpi=200)
            axes[0].imshow(rgb); axes[0].set_title("A  Original MRI", fontweight="bold")
            overlay(axes[1], rgb, R2, "seismic", True)
            axes[1].set_title("B  LRP - missed true class", fontweight="bold")
            overlay(axes[2], rgb, cam2, "jet", False)
            axes[2].set_title("C  Grad-CAM - missed true class", fontweight="bold")
            for a in axes:
                a.set_xticks([]); a.set_yticks([])
            fig4.suptitle(f"Case B counterfactual target | explaining "
                          f"{CLASS_SHORT[CLASS_NAMES[meta['true']]]} "
                          f"(not the predicted class)", fontsize=9.2,
                          fontweight="bold", y=0.99)
            fig4.tight_layout(rect=(0, 0.02, 1, 0.93))
            fig4.savefig(FIG / "fig_case_B_missed_class.png", bbox_inches="tight")
            plt.close(fig4)

    np.savez_compressed(RESULTS / "attributions.npz", **store)
    (RESULTS / "case_register.json").write_text(json.dumps(cases, indent=2),
                                                 encoding="utf-8")
    print("done.", flush=True)


if __name__ == "__main__":
    main()
