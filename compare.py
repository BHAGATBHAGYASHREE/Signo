"""Validation-only comparisons. The release checkpoints stay read-only."""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from net import device, features, restore
from train import train


def dense_network():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3072, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, 43),
    )


@torch.inference_mode()
def feature_test(model, images, targets, removed):
    correct = 0
    for start in range(0, len(images), 128):
        batch = torch.tensor(images[start : start + 128], device=device)
        inputs = features(batch)
        inputs[:, removed] = 0
        predicted = model(inputs).argmax(1).cpu().numpy()
        correct += int((predicted == targets[start : start + 128]).sum())
    return correct


def compare():
    data = np.load("val.npz")
    images, targets = data["x"], data["y"]
    with tempfile.TemporaryDirectory() as folder:
        train("dense", 8, 0.002, False, factory=dense_network, output=Path(folder))
        dense = dense_network()
        dense.load_state_dict(
            torch.load(Path(folder) / "dense.pt", map_location="cpu", weights_only=True)
        )
        dense.to(device).eval()
        results = {"validation_size": len(targets)}
        for name, model in [
            ("dense", dense),
            ("baseline", restore("baseline", device)),
            ("optimized", restore("optimized", device)),
        ]:
            results[name] = dict(
                parameters=sum(p.numel() for p in model.parameters()),
                correct=feature_test(model, images, targets, []),
            )
        masks = {
            "brightness only": [1, 2],
            "no red": [1],
            "no blue": [2],
            "color only": [0],
        }
        results["mask_correct"] = {
            key: feature_test(model, images, targets, idx) for key, idx in masks.items()
        }
        results["dense_epochs"] = [
            json.loads(line)
            for line in (Path(folder) / "epochs.jsonl").read_text().splitlines()
        ]
        Path("reports/comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    compare()
