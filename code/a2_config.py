"""Assignment 2 (WQF7009 XAI) - shared configuration.

Student: YANG YUYANG (26060369)
All paths are relative to the submission folder (the parent of this `code` dir).
"""
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

SUBMISSION = Path(__file__).resolve().parent.parent
XAI_SERIES = SUBMISSION / "xai-series"
DATA_ROOT = XAI_SERIES / "data" / "brain_mri"
TRAIN_ROOT = DATA_ROOT / "training"
TEST_ROOT = DATA_ROOT / "testing"
CODE = SUBMISSION / "code"
FIG = SUBMISSION / "figures"
RESULTS = SUBMISSION / "results"
CHECKPOINT = RESULTS / "vgg16_brain_tumor_head.pt"
FEATURE_CACHE = RESULTS / "pooled_features.npz"

for _d in (FIG, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
CLASS_SHORT = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "no_tumor": "No tumour",
    "pituitary_tumor": "Pituitary",
}
TUMOUR_IDX = [0, 1, 3]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

SEED = 26060369


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


from torchvision.models import VGG16_Weights  # noqa: E402


def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class CNNModel(nn.Module):
    """Identical wrapper to the supplied 05_lrp.py: an ImageNet-pretrained
    torchvision VGG16 whose final Linear layer is replaced by a 4-way
    brain-tumour head.  Keeping this layout is what makes 05_lrp.py's
    dense_to_conv() LRP rewrite applicable."""

    def __init__(self):
        super().__init__()
        self.vgg16 = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.vgg16.classifier[6] = nn.Linear(4096, len(CLASS_NAMES))

    def forward(self, x):
        return self.vgg16(x)
