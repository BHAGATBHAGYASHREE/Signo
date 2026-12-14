import cv2
import numpy as np
import torch
from torch import nn

torch.set_num_threads(4)
device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"


def transform(im, angle=0, scale=1, blur=0):
    h, w = im.shape[:2]
    if angle or scale != 1:
        mat = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
        im = cv2.warpAffine(im, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if blur:
        im = cv2.GaussianBlur(im, (0, 0), blur * w / 32)
    return im


def features(x):
    # Standardized luminance keeps edges visible under exposure shifts.
    x = x.float().permute(0, 3, 1, 2)
    gray = x.mean(1, keepdim=True)
    centered = gray - gray.mean((2, 3), keepdim=True)
    contrast = (centered.square().mean((2, 3), keepdim=True) + 25).sqrt()
    # OpenCV stores blue first and red last.
    brightness = centered / contrast
    red = (x[:, 2:3] - gray) / contrast
    blue = (x[:, :1] - gray) / contrast
    return torch.cat([brightness, red, blue], dim=1).contiguous()


def network():
    layers = []
    inputs = 3
    # Each block learns patterns, then halves the image size.
    for width in [32, 64, 96]:
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(inputs, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ]
            )
            inputs = width
        layers.extend([nn.MaxPool2d(2), nn.Dropout(0.1)])
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(96 * 16, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 43),
    )


def restore(name, where="cpu"):
    model = network()
    model.load_state_dict(
        torch.load(f"models/{name}.pt", map_location="cpu", weights_only=True)
    )
    return model.to(where).eval()
