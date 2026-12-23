"""Image descriptors. Each function maps a list of image paths (or arrays) to
an (n_images, dim) float32 array."""
from __future__ import annotations

import numpy as np


def _load(img, size):
    import cv2
    if isinstance(img, (str, bytes)) or hasattr(img, "__fspath__"):
        img = cv2.imread(str(img), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img)
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def hog(images, size=(960, 540), cell=30, orientations=9, block=2):
    """HOG as in the paper: 960x540 image, 30x30-pixel cells, concatenated.
    The paper reports 50 bins per cell without block details; set
    orientations=50, block=1 to follow that literally."""
    import cv2
    from skimage.feature import hog as sk_hog
    out = []
    for im in images:
        g = cv2.cvtColor(_load(im, size), cv2.COLOR_BGR2GRAY)
        out.append(sk_hog(g, orientations=orientations, pixels_per_cell=(cell, cell),
                          cells_per_block=(block, block), feature_vector=True))
    return np.asarray(out, dtype=np.float32)


def resnet101(images, size=(640, 360), device=None, batch=16):
    """Global-average-pooled final conv features of an ImageNet ResNet-101
    (2048-D). Needs torch + torchvision (not available in the sandbox where this
    was written, so this path is untested)."""
    import torch
    import torchvision
    from torchvision.models import ResNet101_Weights
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    w = ResNet101_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet101(weights=w)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            ims = [_load(im, size)[:, :, ::-1] for im in images[s:s + batch]]
            x = torch.from_numpy(np.stack(ims).copy()).to(device).permute(0, 3, 1, 2).float() / 255
            feats.append(net((x - mean) / std).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def from_npy(path):
    """Precomputed descriptors (e.g. MixVPR, AnyLoc, NetVLAD) saved as .npy."""
    return np.load(path).astype(np.float32)
