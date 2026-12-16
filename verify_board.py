"""Compare both predictors on two OpenCV calibration photos."""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

import dinoseg3 as app

HASHES = [
    "9621899098adffa1440c8264606bb7be535ccfd9ad126ae8e0bd9b0c5a5b8676",
    "052e700bbcc865c112958ec2ea105cb1bce4deca50ac8d6efae13adca9df7a2c",
]
# Approximate corners of the printed checker pattern, excluding the frame.
CORNERS = np.array([[192, 40], [610, 117], [467, 412], [221, 364]], np.int32)


def verify(source, folder):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    paths = []
    for i, digest in enumerate(HASHES, 1):
        photo = source / f"left0{i}.jpg"
        if app.image_digest(photo) != digest:
            raise ValueError(f"Expected OpenCV 4.10.0 sample {photo.name}")
        copy = folder / photo.name
        copy.write_bytes(photo.read_bytes())
        paths.append(copy)
    a, b = paths
    batch = app.Batch(paths)
    for x, y, c in [
        (355, 140, 0),
        (389, 139, 0),
        (110, 95, 1),
        (365, 390, 1),
        (80, 265, 1),
    ]:
        batch.edit(a, (y // 12, x // 16), c)
    reference = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(reference, CORNERS, 1)
    for mode in ("knn", "linear"):
        app.main(
            ["--export", str(folder / mode), "--predictor", mode, *map(str, paths)]
        )
        pred = cv2.imread(str(folder / mode / (b.name + ".mask.png")), 0) == 0
        intersection = np.count_nonzero(reference & pred)
        union = np.count_nonzero(reference | pred)
        print(
            mode, intersection, union, "approximate IoU", round(intersection / union, 3)
        )
    # Remove only the cosine cutoff to isolate its effect on coverage.
    samples, labels = batch.training()
    votes = labels[(app.features(b) @ samples.T).argmax(-1)]
    free = (
        cv2.resize(votes.byte().numpy(), (640, 480), interpolation=cv2.INTER_NEAREST)
        == 0
    )
    print(
        "no cutoff",
        np.count_nonzero(free & reference),
        np.count_nonzero(free | reference),
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(sys.argv[1]), Path(tmp))
