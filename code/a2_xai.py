"""a2_xai.py - attribution methods used in Assignment 2.

Both methods are propagation-based feature-importance explanations from the
course (Topic 3/5 "Propagation-based explanations"; Lecture 6 discusses their
evaluation).  LRP is a direct adaptation of the supplied `xai-series/05_lrp.py`
(Bach et al., 2015; Montavon et al., 2019 tutorial).  Grad-CAM is the second
method (Selvaraju et al., 2017), also shown in Lecture 6 for model-dependence
and user studies.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_config import (  # noqa: E402
    CHECKPOINT, CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    RESULTS, TEST_ROOT, device,
)
from a2_config import CNNModel  # noqa: E402  (re-exported below)

__all__ = ["CNNModel", "load_model", "load_image", "un_normalise",
           "lrp_relevance", "grad_cam", "to_display"]

DEV = device()
LAST_DIAG = {}          # diagnostic of the last LRP call (conservation bookkeeping)


# --------------------------------------------------------------------------
# Model / image helpers
# --------------------------------------------------------------------------
def load_model(state_dict_path=CHECKPOINT, eval_mode=True):
    model = CNNModel()
    sd = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model.to(DEV)
    if eval_mode:
        model.eval()          # disables Dropout: crucial for LRP and Grad-CAM
    return model


def image_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_image(path):
    """Return (normalised CHW tensor for the model, RGB uint8 for display)."""
    p = Path(path)
    if not p.is_absolute():
        p = RESULTS.parent / path       # submission root
    rgb = Image.open(p).convert("RGB")
    arr = np.asarray(rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))
    x = image_transform()(rgb)
    return x, arr


def un_normalise(x):
    """Only for sanity/plotting; display normally uses the raw resized RGB."""
    t = x.clone().detach().cpu()
    for c in range(3):
        t[c] = t[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    return (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


# --------------------------------------------------------------------------
# LRP  -  adapted from xai-series/05_lrp.py
# --------------------------------------------------------------------------
def _new_layer(layer, g):
    """Clone a layer and pass its parameters through the function g."""
    layer = copy.deepcopy(layer)
    try:
        layer.weight = torch.nn.Parameter(g(layer.weight))
    except AttributeError:
        pass
    try:
        layer.bias = torch.nn.Parameter(g(layer.bias))
    except AttributeError:
        pass
    return layer


def _dense_to_conv(layers):
    """Convert VGG16 classifier Linear layers to equivalent Conv2d layers."""
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:                       # 25088 -> 4096, with 7x7 maps
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:                            # 4096 -> 4096 / 4096 -> 4
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers.append(newlayer)
        else:
            newlayers.append(layer)
    return newlayers


def _linear_layer_indices(model):
    offset = len(model.vgg16._modules["features"]) + 1
    return [offset + i for i, layer in enumerate(model.vgg16._modules["classifier"])
            if isinstance(layer, nn.Linear)]


def _fold_normalisation(model):
    """Return (first Conv2d with ImageNet normalisation folded into it,
    remaining feature layers, raw-mean, raw-std tensors).

    y = W (x_raw - m)/s + b = (W/s) x_raw + (b - sum_c W_c m_c/s_c).
    LRP's z-rule assumes non-negative inputs, so the relevance propagation is
    run on x_raw in [0, 1] with this algebraically identical first layer.
    """
    conv0 = model.vgg16.features[0]
    m = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    with torch.no_grad():
        W = conv0.weight.detach()
        b = conv0.bias.detach()
        Wf = (W / s).clone()
        bf = (b - (W * (m / s)).sum(dim=(1, 2, 3))).clone()
    # torchvision pads the NORMALISED input with zeros; that corresponds to
    # padding the RAW input with the channel means.  Fold padding into the
    # input so the first convolution can use padding=0 and stay exact.
    folded = nn.Conv2d(3, conv0.out_channels, conv0.kernel_size,
                       conv0.stride, (0, 0))
    folded.weight = nn.Parameter(Wf)
    folded.bias = nn.Parameter(bf)
    return folded, list(model.vgg16._modules["features"])[1:], m, s


def lrp_relevance(model, image_chw, target=None, composite=True):
    """Layer-wise Relevance Propagation for VGG16.

    Relevance starts as a one-hot vector at the output score of `target`
    (the predicted class by default) and is redistributed backwards, layer by
    layer, using the LRP-gamma / LRP-epsilon / LRP-0 composite rules from
    05_lrp.py.  The basic LRP-0 rule conserves relevance, but this composite
    includes an additive epsilon stabiliser and treats biases through rho(),
    so it is designed for readable heatmaps rather than exact conservation;
    LAST_DIAG records how much of the target logit reaches the input pixels.
    Input normalisation is folded into the first convolution so that the
    propagation sees raw, non-negative [0,1] pixels (the z-rule assumes this)
    while the forward function remains algebraically identical.

    Returns a signed 2-D numpy array of pixel relevance (channels summed).
    """
    model.eval()
    folded, feature_layers, m, s = _fold_normalisation(model)
    # Undo the normalisation: LRP works on the raw, non-negative [0,1] pixels.
    raw = (image_chw.detach().clone().to(DEV) * s[0] + m[0]).clamp(0, 1)
    C, H, W = raw.shape
    padded = torch.empty(1, 3, H + 2, W + 2, dtype=raw.dtype, device=DEV)
    for c in range(3):
        padded[:, c].fill_(m[0, c, 0, 0].item())
    padded[:, :, 1:-1, 1:-1] = raw
    image = padded
    image.requires_grad_(False)

    # Step 1: flatten the network into a list of layers
    layers = ([folded] + feature_layers
              + [model.vgg16._modules["avgpool"]]
              + _dense_to_conv(list(model.vgg16._modules["classifier"])))
    linear_idx = _linear_layer_indices(model)
    n_layers = len(layers)

    # Step 2: forward pass, storing every activation
    activations = [image] + [None] * n_layers
    with torch.no_grad():
        for layer in range(n_layers):
            if layer in linear_idx and layer == linear_idx[0]:
                activations[layer] = activations[layer].reshape(1, 512, 7, 7)
            a = layers[layer].forward(activations[layer])
            if isinstance(layers[layer], nn.AdaptiveAvgPool2d):
                a = torch.flatten(a, start_dim=1)
            activations[layer + 1] = a

    # The rewritten final layer is a 1x1 Conv2d, so its output is (1, 4, 1, 1).
    # Keep that shape for the one-hot relevance tensor, but report flat logits.
    act_np = activations[-1].detach().cpu().numpy()
    flat = act_np.reshape(act_np.shape[0], -1)             # (1, 4)
    if target is None:
        target = int(flat.argmax(axis=1)[0])
    one_hot_flat = np.zeros_like(flat)
    one_hot_flat[0, target] = flat[0, target]
    activations[-1] = torch.tensor(one_hot_flat.reshape(act_np.shape),
                                   dtype=torch.float32, device=DEV)

    # Step 3: backward redistribution of relevance
    relevances = [None] * n_layers + [activations[-1]]
    for layer in range(n_layers - 1, -1, -1):
        current = layers[layer]
        if isinstance(current, nn.MaxPool2d):
            layers[layer] = nn.AvgPool2d(2)   # 05_lrp.py: maxpool -> avgpool
            current = layers[layer]
        if isinstance(current, (nn.Conv2d, nn.AvgPool2d, nn.Linear)):
            activations[layer] = activations[layer].data.requires_grad_(True)

            # Composite rules by depth, as in the supplied starter script
            if layer <= 16:      # lower layers: LRP-gamma, favour positives
                rho = lambda p: p + 0.25 * p.clamp(min=0)
                incr = lambda z: z + 1e-9
            elif layer <= 30:    # middle layers: LRP-epsilon, suppress noise
                rho = lambda p: p
                incr = lambda z: z + 1e-9 + 0.25 * ((z ** 2).mean() ** .5).data
            else:                # upper layers: LRP-0 basic rule
                rho = lambda p: p
                incr = lambda z: z + 1e-9

            z = incr(_new_layer(layers[layer], rho).forward(activations[layer]))
            s = (relevances[layer + 1] / z).data
            (z * s).sum().backward()
            c = activations[layer].grad
            relevances[layer] = (activations[layer] * c).data
        else:
            # ReLU / Dropout: pass relevance through unchanged (eval mode)
            relevances[layer] = relevances[layer + 1]

    Rp = relevances[0].detach().cpu().numpy()[0]       # (3, 226, 226)
    R = Rp[:, 1:-1, 1:-1].sum(axis=0)                 # crop padding, sum RGB
    LAST_DIAG["sum_all_pixels_including_bias_padding"] = float(Rp.sum())
    LAST_DIAG["sum_image_pixels"] = float(R.sum())
    LAST_DIAG["target_logit"] = float(flat[0, target])
    return R, target, flat[0]


# --------------------------------------------------------------------------
# Grad-CAM  -  second XAI method (Lecture 6, Selvaraju et al. 2017)
# --------------------------------------------------------------------------
def grad_cam(model, image_chw, target=None, layer_index=29):
    """Grad-CAM at vgg16.features[layer_index] (default: last conv + ReLU).

    alpha_k = mean_{i,j} d y_target / d A^k_{ij};  L = ReLU(sum_k alpha_k A^k).
    Negative gradients are discarded by the ReLU, so the map only shows
    evidence that *supports* the target class.
    Returns (normalised 224x224 map in [0,1], target index, raw logits).
    """
    model.eval()
    x = image_chw.detach().clone().to(DEV).unsqueeze(0)
    target_layer = model.vgg16.features[layer_index]
    store = {}

    def fwd_hook(_m, _i, o):
        store["a"] = o
        o.retain_grad()

    h = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if target is None:
            target = int(logits.max(1).indices.item())
        logits[0, target].backward()
    finally:
        h.remove()

    a = store["a"]                                # (1, K, h, w)
    g = a.grad                                    # (1, K, h, w)
    alpha = g.mean(dim=(2, 3), keepdim=True)      # (1, K, 1, 1)
    cam = F.relu((alpha * a).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE),
                        mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    mx = np.percentile(cam, 99.5)
    cam = np.clip(cam / (mx + 1e-12), 0, 1)
    return cam, target, logits.detach().cpu().numpy()[0]


# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------
def signed_display(R, percentile=99.5):
    """Symmetric normalisation for a diverging (seismic) colour scale."""
    v = np.percentile(np.abs(R), percentile)
    return np.clip(R / (v + 1e-12), -1, 1)


def blurred_baseline(x_chw, sigma=11):
    """Gaussian-blurred version of the SAME image, used as the removal
    baseline for insertion/deletion (Lecture 3 'blur masking'; Lecture 6 warns
    that the removal choice favours similarly-defined explanations)."""
    import cv2
    arr = un_normalise(x_chw)
    blur = cv2.GaussianBlur(arr, (0, 0), sigma)
    t = torch.tensor(blur / 255.0, dtype=torch.float32).permute(2, 0, 1)
    for c in range(3):
        t[c] = (t[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return t.to(DEV), arr, blur
