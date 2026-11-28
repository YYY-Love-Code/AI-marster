"""03_evaluate_explanations.py - quantitative assessment from Lecture 6.

Everything here comes from the course material on "Evaluating XAI":
  * Sanity checks (Adebayo et al. 2018): model randomisation and data
    randomisation.  Explanations must change when the model or the labels
    change; we measure Spearman rank correlation of the resulting maps.
  * Ablation metrics (RISE / Petsiuk 2018; Samek 2015): insertion and
    deletion AUC, with a blurred-image baseline (Lecture 3 "blur masking").
    Lecture 6 warns that the removal choice favours similarly-defined methods,
    so a single baseline is used for BOTH methods.
  * Sensitivity-n (Ancona et al. 2018): additivity of attribution scores,
    relevant because Lecture 6 notes LRP/IntGrad are additive while Grad-CAM
    is not.
  * Agreement between the two methods, and an objective region-relevance
    score using an Otsu brain-tissue foreground mask.  This is NOT a tumour
    annotation and is never used to claim localisation accuracy.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.stats import pearsonr, spearmanr
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import (  # noqa: E402
    CLASS_NAMES, CLASS_SHORT, FEATURE_CACHE, FIG, IMAGE_SIZE, RESULTS,
    SEED, set_seed,
)
from a2_xai import (  # noqa: E402
    blurred_baseline, grad_cam, load_image, load_model, lrp_relevance,
)

set_seed(SEED)
torch.set_num_threads(8)
STEPS = np.linspace(0, 1, 11)


# --------------------------------------------------------------------------
def softmax_np(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def prob_target(model, x, target):
    with torch.no_grad():
        out = model(x.unsqueeze(0)).detach().cpu().numpy()[0]
    return float(softmax_np(out)[target])


def brain_mask(rgb, erode=6):
    """Objective, reproducible foreground (brain + skull) mask.
    NOT a tumour annotation - used only to quantify attribution leakage
    outside the anatomy."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    t = threshold_otsu(g)
    m = g > t
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    m = ndi.binary_closing(m, iterations=2)
    m = ndi.binary_erosion(m, iterations=erode)
    return m


def region_scores(values, mask, positive_only=True):
    v = np.clip(values, 0, None) if positive_only else np.abs(values)
    tot = v.sum() + 1e-12
    inside = v[mask].sum() / tot
    top = np.zeros_like(v, dtype=bool)
    flat = np.argsort(v.ravel())[::-1][:max(1, int(0.1 * v.size))]
    top.ravel()[flat] = True
    return {
        "inside_brain_fraction": float(inside),
        "outside_brain_leakage": float(1 - inside),
        "top10pct_inside_brain": float(v[top & mask].sum() / (v[top].sum() + 1e-12)),
    }


# --------------------------------------------------------------------------
def ablation_curves(model, x, baseline, attr, target, rng):
    """Return deletion and insertion probability curves for one attribution."""
    order = np.argsort(attr.ravel())[::-1]      # most supportive first
    n = order.size
    x_np = x.detach().cpu().numpy()
    b_np = baseline.detach().cpu().numpy()
    dele, inse = [], []
    for s in STEPS:
        k = int(round(s * n))
        mask = np.ones(n, dtype=np.float32)
        if k:
            mask[order[:k]] = 0.0
        mask = mask.reshape(1, IMAGE_SIZE, IMAGE_SIZE)
        dele.append(prob_target(model, torch.tensor(x_np * mask + b_np * (1 - mask)),
                                target))
        inse.append(prob_target(model, torch.tensor(x_np * (1 - mask) + b_np * mask),
                                target))
    # random-order control (one draw, documented as such)
    rand = rng.permutation(n)
    ctrl = []
    for s in STEPS:
        k = int(round(s * n))
        mask = np.ones(n, dtype=np.float32)
        if k:
            mask[rand[:k]] = 0.0
        mask = mask.reshape(1, IMAGE_SIZE, IMAGE_SIZE)
        ctrl.append(prob_target(model, torch.tensor(x_np * mask + b_np * (1 - mask)),
                                target))
    auc = lambda c: float(np.trapezoid(c, STEPS))
    return {"deletion": dele, "insertion": inse, "random_deletion": ctrl,
            "deletion_auc": auc(dele), "insertion_auc": auc(inse),
            "random_deletion_auc": auc(ctrl)}


def sensitivity_n(model, x, baseline, attr, target, rng,
                  fractions=(0.05, 0.15, 0.30), n_draws=40):
    """Pearson r between sum(attribution over S) and f(x)-f(x with S blurred)."""
    f0 = prob_target(model, x, target)
    a = np.asarray(attr, dtype=float)
    a = a / (np.abs(a).sum() + 1e-12)
    res = {}
    n = a.size
    for f in fractions:
        k = int(f * n)
        sums, drops = [], []
        for _ in range(n_draws):
            idx = rng.choice(n, size=k, replace=False)
            m = np.ones(n, dtype=np.float32); m[idx] = 0.0
            m = m.reshape(1, IMAGE_SIZE, IMAGE_SIZE)
            xm = torch.tensor(x.detach().cpu().numpy() * m +
                              baseline.detach().cpu().numpy() * (1 - m))
            sums.append(a.ravel()[idx].sum())
            drops.append(f0 - prob_target(model, xm, target))
        r = pearsonr(sums, drops)[0] if np.std(drops) > 1e-9 else float("nan")
        res[f"{int(f*100)}pct"] = {"pearson_r": float(r),
                                   "draws": n_draws,
                                   "mean_drop": float(np.mean(drops))}
    return res


# --------------------------------------------------------------------------
def randomise_model(model, level):
    """Cascading randomisation (Adebayo 2018): 'head' replaces the final
    Linear; 'last_conv' additionally replaces features[28]."""
    m = copy.deepcopy(model)
    torch.manual_seed(SEED + 7)
    with torch.no_grad():
        if level in ("head", "last_conv"):
            w = m.vgg16.classifier[6].weight
            w.copy_(torch.randn_like(w) * w.std())
            m.vgg16.classifier[6].bias.copy_(torch.randn_like(
                m.vgg16.classifier[6].bias) * 0.1)
        if level == "last_conv":
            w = m.vgg16.features[28].weight
            w.copy_(torch.randn_like(w) * w.std())
    m.eval()
    return m


def data_randomised_model(epochs=15):
    """Data randomisation (Lecture 6): retrain the head on shuffled labels."""
    from importlib import import_module
    tr = import_module("01_prepare_and_train")
    d = np.load(FEATURE_CACHE)
    x, y = d["x_train"], d["y_train"].copy()
    rng = np.random.default_rng(SEED + 99)
    rng.shuffle(y)                       # labels no longer relate to images
    head = tr.train_head(x, y, epochs, seed=SEED + 123)
    model = load_model()
    tr.install_head(model, head)
    model.eval()
    return model


def main():
    cases = json.loads((RESULTS / "case_register.json").read_text(encoding="utf-8"))
    att = np.load(RESULTS / "attributions.npz")
    model = load_model()
    rng = np.random.default_rng(SEED)
    out = {"cases": {}, "sanity": {}, "sensitivity_n": {},
           "settings": {
               "ablation_steps": STEPS.tolist(),
               "removal_baseline": "Gaussian blur of the same image (sigma=11), "
                                   "applied identically to both methods",
               "deletion_order": "descending attribution (positive LRP relevance; "
                                 "Grad-CAM value)",
               "random_control": "one random pixel ordering per case and method",
               "sensitivity_draws": 40,
               "seed": SEED,
           }}

    # ---------------- per-case ablation, region score, agreement -----------
    for key, meta in cases.items():
        print(f"== Ablation / region / agreement: case {key} ==", flush=True)
        x, rgb = load_image(meta["path"])
        baseline, _, _ = blurred_baseline(x)
        target = meta["target"]
        R, cam = att[f"{key}_R"], att[f"{key}_cam"]
        bm = brain_mask(rgb)
        rec = {
            "lrp_ablation": ablation_curves(model, x, baseline, R, target, rng),
            "gradcam_ablation": ablation_curves(model, x, baseline, cam, target, rng),
            "lrp_region": region_scores(R, bm),
            "gradcam_region": region_scores(cam, bm),
            "lrp_gradcam_spearman": float(spearmanr(R.ravel(), cam.ravel()).statistic),
            "brain_mask_fraction": float(bm.mean()),
        }
        out["cases"][key] = rec
        print(f"   LRP del/ins AUC {rec['lrp_ablation']['deletion_auc']:.3f}/"
              f"{rec['lrp_ablation']['insertion_auc']:.3f} | "
              f"Grad-CAM {rec['gradcam_ablation']['deletion_auc']:.3f}/"
              f"{rec['gradcam_ablation']['insertion_auc']:.3f} | "
              f"agreement rho={rec['lrp_gradcam_spearman']:.3f}", flush=True)

    # ---------------- Sensitivity-n on the main case -----------------------
    for key in ("A", "B"):
        if key not in cases:
            continue
        print(f"== Sensitivity-n: case {key} ==", flush=True)
        x, rgb = load_image(cases[key]["path"])
        baseline, _, _ = blurred_baseline(x)
        target = cases[key]["target"]
        out["sensitivity_n"][key] = {
            "lrp": sensitivity_n(model, x, baseline, att[f"{key}_R"], target, rng),
            "gradcam": sensitivity_n(model, x, baseline, att[f"{key}_cam"], target, rng),
        }

    # ---------------- Sanity checks on case A ------------------------------
    print("== Sanity checks (model / data randomisation) ==", flush=True)
    key = "A" if "A" in cases else list(cases)[0]
    x, rgb = load_image(cases[key]["path"])
    target = cases[key]["target"]
    R0, c0 = att[f"{key}_R"], att[f"{key}_cam"]
    for level in ("head", "last_conv"):
        m = randomise_model(model, level)
        R1, _, _ = lrp_relevance(m, x, target=target)
        c1, _, _ = grad_cam(m, x, target=target)
        out["sanity"][f"model_randomisation_{level}"] = {
            "lrp_spearman": float(spearmanr(R0.ravel(), R1.ravel()).statistic),
            "gradcam_spearman": float(spearmanr(c0.ravel(), c1.ravel()).statistic),
            "description": ("final classifier randomised" if level == "head"
                            else "final classifier + last conv block randomised"),
        }
        print(f"   {level}: LRP rho={out['sanity'][f'model_randomisation_{level}']['lrp_spearman']:.3f} "
              f"Grad-CAM rho={out['sanity'][f'model_randomisation_{level}']['gradcam_spearman']:.3f}",
              flush=True)
        del m
    try:
        m = data_randomised_model()
        R2, _, _ = lrp_relevance(m, x, target=target)
        c2, _, _ = grad_cam(m, x, target=target)
        out["sanity"]["data_randomisation"] = {
            "lrp_spearman": float(spearmanr(R0.ravel(), R2.ravel()).statistic),
            "gradcam_spearman": float(spearmanr(c0.ravel(), c2.ravel()).statistic),
            "description": "head retrained on shuffled training labels (15 epochs)",
        }
        print(f"   data: LRP rho={out['sanity']['data_randomisation']['lrp_spearman']:.3f} "
              f"Grad-CAM rho={out['sanity']['data_randomisation']['gradcam_spearman']:.3f}",
              flush=True)
    except Exception as e:
        print("   data randomisation failed:", repr(e), flush=True)
        out["sanity"]["data_randomisation"] = {"error": repr(e)}

    (RESULTS / "explanation_metrics.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    # ---------------- figures ---------------------------------------------
    make_ablation_figure(out)
    make_sanity_figure(out)
    print("done.", flush=True)


def make_ablation_figure(out):
    ks = list(out["cases"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=200)
    for ax, curve, title in zip(axes, ["deletion", "insertion"],
                                ["Deletion: hide the most supportive pixels",
                                 "Insertion: reveal the most supportive pixels"]):
        for meth, col, lab in [("lrp_ablation", "#b22222", "LRP"),
                               ("gradcam_ablation", "#1f5f9e", "Grad-CAM")]:
            arr = np.array([out["cases"][k][meth][curve] for k in ks])
            mu, sd = arr.mean(0), arr.std(0)
            ax.plot(STEPS * 100, mu, "-o", ms=3.5, lw=1.9, color=col, label=lab)
            ax.fill_between(STEPS * 100, mu - sd, mu + sd, color=col, alpha=0.13)
        ctrl = np.array([out["cases"][k]["lrp_ablation"]["random_deletion"]
                         for k in ks]).mean(0)
        if curve == "deletion":
            ax.plot(STEPS * 100, ctrl, "--", color="#777777", lw=1.4,
                    label="random order (control)")
        ax.set_xlabel("pixels removed / revealed (%)")
        ax.set_ylabel("P(target class)")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Insertion / deletion ablation, mean over the four case images",
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_ablation_curves.png", bbox_inches="tight")
    plt.close(fig)


def make_sanity_figure(out):
    s = out["sanity"]
    labels, lrp, gc = [], [], []
    nice = {"model_randomisation_head": "randomised\nclassifier head",
            "model_randomisation_last_conv": "randomised head\n+ last conv block",
            "data_randomisation": "shuffled\ntraining labels"}
    for k, lab in nice.items():
        if k in s and "lrp_spearman" in s[k]:
            labels.append(lab); lrp.append(s[k]["lrp_spearman"])
            gc.append(s[k]["gradcam_spearman"])
    if not labels:
        return
    xpos = np.arange(len(labels)); w = 0.34
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=200)
    ax.bar(xpos - w / 2, lrp, w, color="#b22222", label="LRP")
    ax.bar(xpos + w / 2, gc, w, color="#1f5f9e", label="Grad-CAM")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Spearman rho vs original map")
    ax.set_ylim(-0.25, 1.05)
    ax.set_title("Randomisation sanity checks (Lecture 6, Adebayo et al. 2018)",
                 fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    for i, (a, b) in enumerate(zip(lrp, gc)):
        ax.text(i - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sanity_checks.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
