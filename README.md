# Brain-tumour MRI classification: LRP and Grad-CAM explanations

WQF7009 Explainable AI · Assignment 2 · YANG YUYANG (26060369)

Source code, figures and numerical results for the submitted report and slides.
A single ImageNet-pretrained VGG16 is explained with two propagation-based
methods — LRP (following the course's `05_lrp.py`) and Grad-CAM — and the
explanations are checked with the evaluation tools from Lecture 6.

## What is in this repository, and what is not

The 3264 MRI images (~89 MB, all JPEG) **are committed** under
`xai-series/data/brain_mri/{training,testing}/<class>/`, so the folder layout
is visible directly. `code/download_data.py` can rebuild that layout from the
source archive and verify it against the recorded SHA-256.

Large derived artefacts are not stored:

| Item | Size | Why | How to get it |
| --- | --- | --- | --- |
| `vgg16_brain_tumor_head.pt` | 512 MB | Exceeds GitHub's 100 MB per-file limit | `python code/01_prepare_and_train.py` |
| `classifier_head.pt` | 64 MB | Derived artefact | same script |
| `pooled_features.npz` | 17 MB | Cached embeddings | same script |
| Report and slides | ~13 MB | Uploaded to the course portal as the assessed submission | see the submission bundle |

The dataset is verified against the SHA-256 recorded in
`results/download_record.json` (commit `3ea9f4eae54c67e5bddbf6f7a73582967a5f5f79`,
master branch, 2020-05-24). A changed upstream archive makes the download
script stop rather than silently building a different dataset.

## Quick start

```bash
python code/download_data.py            # optional: rebuild / re-verify the images
python code/01_prepare_and_train.py     # cache features, train the head, evaluate
python code/02_explain_cases.py         # LRP + Grad-CAM maps for cases A-D
python code/03_evaluate_explanations.py # ablation, sensitivity-n, randomisation checks
python code/04_figures.py               # evidence plates and method schematic
python code/05_build_report.py          # English report from the supplied template
python code/06_build_slides.py          # English deck
python code/07_build_chinese.py         # Chinese reading copies
```

`01_prepare_and_train.py --quick` reuses the cached embeddings and the
already-selected epoch count instead of repeating the epoch search.
The report/slide builders read the JSON files in `results/`, so every number
in the documents comes from a file in this repository.

## Layout

```
├── code/
│   ├── a2_config.py                     paths, seed (26060369), CNNModel definition
│   ├── a2_xai.py                        LRP rewrite + Grad-CAM
│   ├── download_data.py                 dataset download and checksum verification
│   ├── 01_prepare_and_train.py
│   ├── 02_explain_cases.py
│   ├── 03_evaluate_explanations.py
│   ├── 04_figures.py
│   ├── 05_build_report.py / 06_build_slides.py / 07_build_chinese.py
├── figures/                             every PNG used in the report and deck
├── results/                             metrics, logs, per-image predictions, attributions
└── xai-series/                          course starter code (00-05, utils.py)
    └── data/brain_mri/                  2870 training + 394 testing images, four classes
```

`xai-series/data/brain_mri/{training,testing}/<class>/` holds 2870 training and
394 testing images across glioma, meningioma, no-tumour and pituitary.

## Environment

Windows · Python 3.13 · CPU only · `torch 2.15.0+cpu`, `torchvision`, `numpy 2.x`,
`matplotlib`, `python-docx`, `python-pptx`, `Pillow`, `scikit-image`, `scipy`.
On this machine `torch_python.dll` additionally needed
`MSVCP140_ATOMIC_WAIT.dll` in `torch/lib/`; a standard VC++ runtime install
normally makes that unnecessary.

## Headline results

- 394 test scans: accuracy **0.761**, balanced accuracy **0.755**.
- Exact-duplicate check: 3027 unique images, 237 extra copies, 166 duplicate
  groups, 64 groups crossing the declared train/test split (171 files, all
  `no_tumor`). Reported as a limitation.
- LRP and Grad-CAM both point at the lesion to the eye, yet their pixel-level
  Spearman rank correlation is ≈ **0.02** over the four explained cases. LRP
  puts positive relevance on the lesion rim and skull with negative relevance
  in the lesion core; Grad-CAM returns a smooth positive-only region.
- Mean deletion AUC 0.598 / 0.379, insertion AUC 0.737 / 0.722, in-brain
  relevance 0.782 / 0.575 (LRP / Grad-CAM).
- The composite LRP rule in `05_lrp.py` is not strictly conservative, so
  `a2_xai.py` records an additivity diagnostic instead of claiming a logit
  decomposition. Normalisation is folded into the first convolution so LRP
  runs on raw `[0,1]` pixels.

## Course sources

| Component | Source |
| --- | --- |
| XAI definition, stakeholder groups, post-hoc explanations | Week 2, Topic 2 notes |
| Removal-based explanations, blur masking, heatmaps as clues | Week 3, Topic 3 notes |
| VGG16, dense-to-conv rewrite, LRP-γ/ε/0 composite rule | Week 4 starter `05_lrp.py` |
| Grad-CAM as a second propagation-based explanation | Lecture 6 |
| Insertion/deletion AUC, sensitivity-n, model and data randomisation, region comparison | Lecture 6, *Evaluating XAI* |

## Limitations

No tumour masks, patient identifiers, scanner protocols or clinical review
are supplied, so the maps cannot be validated as localisation and the model is
not clinically usable. The test split contains no tumour-vs-no-tumour false
positives, so case C is the least confident correctly classified negative and
false-positive costs are discussed as a risk. Duplicate images crossing the
declared split inflate the reported accuracy by an unknown amount. The
quantitative explanation results cover four selected scans, not the whole
test set.
