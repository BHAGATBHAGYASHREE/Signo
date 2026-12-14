from pathlib import Path
import json
import time
import numpy as np
import torch
from torch import nn
from net import device, network, features, transform


def augment_images(batch, rng):
    """Change training images only. Leave some images unchanged."""
    for index, image in enumerate(batch):
        if rng.random() < 0.85:
            angle = rng.uniform(-17, 17)
            scale = rng.uniform(0.79, 1.22)
            blur = 0
            if rng.random() < 0.30:
                blur = rng.uniform(0.35, 1.25)
            batch[index] = transform(image, angle, scale, blur)


def train(name, epochs, lr, augment, factory=network, output=None):
    log = Path("reports/epochs.jsonl") if output is None else output / "epochs.jsonl"
    weights_dir = Path("models") if output is None else output
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    trainset, val = np.load("train.npz"), np.load("val.npz")
    x, y = trainset["x"], trainset["y"]
    validation_images = torch.tensor(val["x"], device=device)
    validation_labels = torch.tensor(val["y"], device=device)
    model = factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0001
    )
    # Give less common signs a little more weight.
    weights = (y.size / 43 / np.bincount(y)) ** 0.25
    loss = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    best, epochs_without_improvement = -1, 0
    for epoch in range(epochs):
        start = time.time()
        model.train()
        for indices in np.array_split(rng.permutation(len(y)), len(y) // 256):
            batch = x[indices]
            if augment:
                augment_images(batch, rng)
            # Predict, measure the error, then adjust the network weights.
            optimizer.zero_grad(set_to_none=True)
            logits = model(features(torch.tensor(batch, device=device)))
            error = loss(logits, torch.tensor(y[indices], device=device))
            error.backward()
            optimizer.step()
        # Check accuracy on signs the network did not train on.
        model.eval()
        with torch.no_grad():
            predictions = []
            for batch in validation_images.split(256):
                scores = model(features(batch))
                predictions.append(scores.argmax(1))
            predictions = torch.cat(predictions)
            accuracy = (predictions == validation_labels).float().mean().item()
        row = dict(
            model=name,
            epoch=epoch + 1,
            lr=optimizer.param_groups[0]["lr"],
            validation=accuracy,
            augmented=augment,
            seconds=round(time.time() - start, 2),
            device=device,
        )
        print(row, flush=True)
        with log.open("a") as f:
            print(json.dumps(row), file=f)
        schedule.step()
        # Save only improvements. Stop after six epochs without one.
        epochs_without_improvement += 1
        if accuracy > best:
            torch.save(model.state_dict(), weights_dir / f"{name}.pt")
            best, epochs_without_improvement = accuracy, 0
        if epochs_without_improvement >= 6:
            break


if __name__ == "__main__":
    train("baseline", 8, 0.002, False)
    train("optimized", 22, 0.003, True)
