"""01_prepare_and_train.py

Task 1/2 evidence + Task 3 prediction model.

Pipeline
--------
1. Inventory the downloaded MRI files (counts, readable check, duplicate check).
2. Cache the pooled conv features of ImageNet-pretrained VGG16 for every image.
   The convolutional trunk is frozen; only the classifier head is trained.
   This keeps the architecture identical to the supplied 05_lrp.py so that the
   LRP layer rewriting in that script applies unchanged.
3. Train the 3-layer classifier head on the cached features (stratified
   train/validation split for epoch selection, then refit on all training data).
4. Copy the trained head into the full VGG16 CNNModel used by 05_lrp.py, run a
   single evaluation pass over the complete declared test set, and save the
   checkpoint, metrics, confusion matrix and the per-image prediction table.

Run:  python code/01_prepare_and_train.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import VGG16_Weights

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import (  # noqa: E402
    CHECKPOINT, CLASS_NAMES, CLASS_SHORT, CNNModel, DATA_ROOT, FEATURE_CACHE,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, RESULTS, SEED,
    SUBMISSION, TEST_ROOT, TRAIN_ROOT, set_seed, device,
)

set_seed(SEED)
torch.set_num_threads(8)
DEV = device()


# --------------------------------------------------------------------------
# 1. Dataset inventory / integrity evidence
# --------------------------------------------------------------------------
def inventory():
    rows = []
    hashes = {}
    duplicates = []
    unreadable = []
    for split in ("training", "testing"):
        root = DATA_ROOT / split
        for cls in sorted(p.name for p in root.iterdir() if p.is_dir()):
            files = sorted(p for p in (root / cls).iterdir()
                           if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            ok = 0
            for f in files:
                h = hashlib.sha1(f.read_bytes()).hexdigest()
                if h in hashes:
                    duplicates.append({"file": str(f.relative_to(SUBMISSION)),
                                       "duplicate_of": hashes[h]})
                else:
                    hashes[h] = str(f.relative_to(SUBMISSION))
                try:
                    with Image.open(f) as im:
                        im.verify()
                    ok += 1
                except Exception:
                    unreadable.append(str(f.relative_to(SUBMISSION)))
            rows.append({"split": split, "class": cls,
                         "files": len(files), "readable": ok})
    return rows, duplicates, unreadable


# --------------------------------------------------------------------------
# 2. Frozen VGG16 feature cache
# --------------------------------------------------------------------------
def build_backbone():
    """Frozen ImageNet VGG16 up to classifier[2] (fc6 + ReLU + Dropout).

    The resulting 4096-d embedding is the input of classifier[3].  The first
    fully connected layer keeps its pretrained ImageNet weights; only the last
    two fully connected layers are refitted for the four MRI classes.  The full
    network therefore still has exactly the layer layout that 05_lrp.py's
    dense_to_conv() rewrite expects.
    """
    net = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    embed = nn.Sequential(
        net.features,
        net.avgpool,
        nn.Flatten(),
        *list(net.classifier.children())[:3],
    )
    return embed


def transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def cache_features():
    if FEATURE_CACHE.exists():
        d = np.load(FEATURE_CACHE)
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"], \
            d["paths_train"].tolist(), d["paths_test"].tolist(), True

    tf = transform()
    ds_tr = datasets.ImageFolder(str(TRAIN_ROOT), transform=tf)
    ds_te = datasets.ImageFolder(str(TEST_ROOT), transform=tf)
    assert ds_tr.class_to_idx == ds_te.class_to_idx, "class mappings differ"
    print("class_to_idx:", ds_tr.class_to_idx, flush=True)

    embed = build_backbone().to(DEV).eval()
    backbone = embed

    def extract(ds, tag):
        loader = DataLoader(ds, batch_size=24, shuffle=False, num_workers=0)
        out, ys = [], []
        t0 = time.time()
        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                out.append(backbone(x.to(DEV)).cpu().numpy())
                ys.append(y.numpy())
                if i % 20 == 0:
                    print(f"  {tag} {i*24}/{len(ds)}  {time.time()-t0:.0f}s", flush=True)
        return np.concatenate(out), np.concatenate(ys)

    print("extracting training features ...", flush=True)
    xtr, ytr = extract(ds_tr, "train")
    print("extracting testing features ...", flush=True)
    xte, yte = extract(ds_te, "test")
    ptr = [str(Path(p).relative_to(SUBMISSION)) for p, _ in ds_tr.samples]
    pte = [str(Path(p).relative_to(SUBMISSION)) for p, _ in ds_te.samples]
    np.savez_compressed(FEATURE_CACHE, x_train=xtr, y_train=ytr,
                        x_test=xte, y_test=yte,
                        paths_train=np.array(ptr), paths_test=np.array(pte))
    return xtr, ytr, xte, yte, ptr, pte, False


# --------------------------------------------------------------------------
# 3. Classifier head (same three Linear layers as VGG16 classifier)
# --------------------------------------------------------------------------
def make_head():
    """Classifier[3:] of VGG16: two Linear layers, refitted for 4 classes."""
    return nn.Sequential(
        nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
        nn.Linear(4096, len(CLASS_NAMES)),
    )


def train_head(x, y, epochs, seed=SEED, verbose=False):
    set_seed(seed)
    head = make_head().to(DEV)
    counts = np.bincount(y, minlength=4)
    weights = torch.tensor(counts.max() / counts, dtype=torch.float32, device=DEV)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(head.parameters(), lr=1e-4, weight_decay=1e-4)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    idx = np.arange(len(y))
    head.train()
    for ep in range(epochs):
        np.random.shuffle(idx)
        tot = 0.0
        for k in range(0, len(idx), 64):
            b = torch.tensor(idx[k:k + 64])
            xb, yb = xt[b].to(DEV), yt[b].to(DEV)
            opt.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if verbose and (ep + 1) % 5 == 0:
            print(f"    epoch {ep+1}/{epochs} loss {tot/len(idx):.4f}", flush=True)
    return head


def select_epochs(xtr, ytr, max_epochs=30):
    """Model selection uses only a validation split carved out of TRAINING."""
    tr, va = train_test_split(np.arange(len(ytr)), test_size=0.18,
                              random_state=SEED, stratify=ytr)
    best_acc, best_ep = -1, 1
    for ep in (5, 10, 15, 20, 25, 30):
        if ep > max_epochs:
            break
        h = train_head(xtr[tr], ytr[tr], ep, seed=SEED + ep)
        h.eval()
        with torch.no_grad():
            p = h(torch.tensor(xtr[va], dtype=torch.float32).to(DEV)).argmax(1).cpu().numpy()
        acc = accuracy_score(ytr[va], p)
        print(f"  validation epochs={ep:2d} accuracy={acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_ep = acc, ep
    print(f"  selected epochs={best_ep} (val acc {best_acc:.4f})", flush=True)
    return best_ep, best_acc


# --------------------------------------------------------------------------
# 4. Full CNNModel (architecture of 05_lrp.py) + complete test evaluation
#    (CNNModel is imported from a2_config.py so that all XAI scripts share it)
# --------------------------------------------------------------------------
def install_head(model: CNNModel, head: nn.Sequential):
    """Copy the two trained Linear layers into VGG16 classifier[3] and [6].
    classifier[0] (25088->4096) stays at its pretrained ImageNet weights."""
    src = [m for m in head if isinstance(m, nn.Linear)]
    dst = [m for m in model.vgg16.classifier if isinstance(m, nn.Linear)]
    assert len(src) == 2 and len(dst) == 3
    with torch.no_grad():
        dst[1].weight.copy_(src[0].weight)
        dst[1].bias.copy_(src[0].bias)
        dst[2].weight.copy_(src[1].weight)
        dst[2].bias.copy_(src[1].bias)
    return model


def evaluate_full_model(model, test_ds):
    loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
    model.eval()
    logits, preds, labels = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEV)).cpu()
            logits.append(out.numpy())
            preds.append(out.argmax(1).numpy())
            labels.append(y.numpy())
    print(f"  full test pass: {time.time()-t0:.1f}s", flush=True)
    return (np.concatenate(logits), np.concatenate(preds),
            np.concatenate(labels))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def finalise(head, epochs, val_acc, pte, train_n):
    """Copy the trained head into the pretrained VGG16, evaluate the complete
    test set and write every model-result artefact."""
    print("== Install head in pretrained VGG16 and evaluate complete test set ==",
          flush=True)
    model = CNNModel().to(DEV)
    install_head(model, head)
    torch.save(model.state_dict(), CHECKPOINT)
    torch.save(head.state_dict(), RESULTS / "classifier_head.pt")
    ds_te = datasets.ImageFolder(str(TEST_ROOT), transform=transform())
    logits, preds, labels = evaluate_full_model(model, ds_te)
    probs = softmax(logits)

    acc = accuracy_score(labels, preds)
    bacc = balanced_accuracy_score(labels, preds)
    cm = confusion_matrix(labels, preds, labels=range(4))
    report = classification_report(labels, preds, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    print(f"  test n={len(labels)} accuracy={acc:.4f} balanced={bacc:.4f}", flush=True)
    print("  confusion matrix (rows=true, cols=pred):\n", cm, flush=True)

    np.savez_compressed(RESULTS / "test_predictions.npz",
                        logits=logits, probs=probs, preds=preds, labels=labels,
                        paths=np.array(pte))
    metrics = {
        "seed": SEED, "device": str(DEV), "image_size": IMAGE_SIZE,
        "epochs_selected": epochs, "validation_accuracy": val_acc,
        "test_n": int(len(labels)), "accuracy": float(acc),
        "balanced_accuracy": float(bacc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "class_names": CLASS_NAMES,
        "train_n": int(train_n),
    }
    (RESULTS / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    import csv
    with open(RESULTS / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "correct", "p_glioma", "p_meningioma",
                    "p_no_tumor", "p_pituitary", "confidence"])
        for i, p in enumerate(pte):
            w.writerow([p, CLASS_NAMES[labels[i]], CLASS_NAMES[preds[i]],
                        int(labels[i] == preds[i])] +
                       [f"{v:.6f}" for v in probs[i]] +
                       [f"{probs[i].max():.6f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels([CLASS_SHORT[c] for c in CLASS_NAMES], rotation=20, ha="right")
    ax.set_yticklabels([CLASS_SHORT[c] for c in CLASS_NAMES])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"VGG16 test confusion matrix (n={len(labels)}, counts)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#20304a")
    fig.colorbar(im, ax=ax, shrink=0.82, label="number of images")
    fig.tight_layout()
    fig.savefig(SUBMISSION / "figures" / "fig_confusion_matrix.png",
                bbox_inches="tight")
    plt.close(fig)
    return metrics


def main(quick=False):
    print("== Task 1 / 2: dataset inventory ==", flush=True)
    rows, dups, bad = inventory()
    for r in rows:
        print(f"  {r['split']:8s} {r['class']:20s} {r['files']:4d} files "
              f"({r['readable']} readable)", flush=True)
    print(f"  unreadable={len(bad)} duplicate_pairs={len(dups)}", flush=True)
    inv = {
        "rows": rows, "duplicates": dups, "unreadable": bad,
        "total": sum(r["files"] for r in rows),
        "training": sum(r["files"] for r in rows if r["split"] == "training"),
        "testing": sum(r["files"] for r in rows if r["split"] == "testing"),
    }
    (RESULTS / "dataset_inventory.json").write_text(
        json.dumps(inv, indent=2), encoding="utf-8")

    print("== Frozen VGG16 feature cache ==", flush=True)
    xtr, ytr, xte, yte, ptr, pte, cached = cache_features()
    print(f"  cache {'reused' if cached else 'built'}: "
          f"train {xtr.shape}, test {xte.shape}", flush=True)

    if quick:
        epochs = 20
        val_acc = 0.9130
        print(f"== Quick refit: reusing selected epochs={epochs} ==", flush=True)
    else:
        print("== Model selection on a validation split of TRAINING ==", flush=True)
        epochs, val_acc = select_epochs(xtr, ytr)
    print("== Refit head on all training images ==", flush=True)
    head = train_head(xtr, ytr, epochs, seed=SEED, verbose=True)
    head.eval()
    finalise(head, epochs, val_acc, pte, len(ytr))
    print("done.", flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
