"""Read the supplied images and make three separate datasets."""

import csv
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

# Signo looks beside this file, even if you run it from another folder.
root = Path(os.getenv("GTSRB", Path(__file__).parent / "archive (8)"))
cv2.setNumThreads(1)


def validation_mask(tracks, labels):
    """Keep photos of the same physical sign together."""
    rng = np.random.default_rng(42)
    validation = np.zeros(len(labels), dtype=bool)
    for sign in range(43):
        sign_tracks = np.unique(tracks[labels == sign])
        count = max(1, round(len(sign_tracks) * 0.14))
        chosen = rng.choice(sign_tracks, count, replace=False)
        validation[np.isin(tracks, chosen)] = True
    return validation


def save_split(name, images, labels, mask):
    selected = labels[mask]
    assert set(selected) == set(range(43)), "Missing sign class"
    print(name, len(selected), "images. Counts by class:", np.bincount(selected))
    np.savez(name, x=images[mask], y=selected)


def prepare():
    training_hashes = set()
    for part, count in [("Train", 39209), ("Test", 12630)]:
        with (root / f"{part}.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == count, "Unexpected number of images"
        assert len({row["Path"] for row in rows}) == count, "Duplicate paths"

        images = np.empty((count, 32, 32, 3), dtype=np.uint8)
        labels = np.array([int(row["ClassId"]) for row in rows])
        tracks = []
        keep = np.ones(count, dtype=bool)

        for index, row in enumerate(rows):
            path = Path(row["Path"])
            assert path.parts[0] == part and ".." not in path.parts
            image = cv2.imread(str(root / path))
            expected_size = (int(row["Height"]), int(row["Width"]))
            assert image is not None and image.shape[:2] == expected_size, path

            # Exclude test images that are exact copies of training images.
            fingerprint = hashlib.sha256(image.tobytes()).digest()
            if part == "Train":
                training_hashes.add(fingerprint)
                tracks.append(path.stem.rsplit("_", 1)[0])
            elif fingerprint in training_hashes:
                keep[index] = False

            images[index] = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)

        if part == "Train":
            validation = validation_mask(np.array(tracks), labels)
            save_split("train", images, labels, ~validation)
            save_split("val", images, labels, validation)
        else:
            print("Excluded overlaps", count - keep.sum())
            assert keep.mean() > 0.98, "Too many duplicates"
            save_split("test", images, labels, keep)


if __name__ == "__main__":
    prepare()
