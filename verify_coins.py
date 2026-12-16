"""Run the real OpenCV entry and verify cross-process export on scikit-image coins."""

import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import dinoseg3 as app

SOURCE = "f8d773fc9cfa6f4d8e5942dc34d0a0788fcaed2a4fefbbed0aef5398d7ef4cba"
# Original photo coordinates, selected from the photo before scoring.
CENTERS = [
    (44, 198),
    (101, 196),
    (154, 197),
    (212, 194),
    (273, 193),
    (347, 188),
    (46, 260),
    (114, 266),
    (173, 262),
    (244, 263),
    (301, 264),
    (358, 271),
]
GAPS = [
    (8, 170),
    (72, 200),
    (128, 215),
    (183, 223),
    (244, 208),
    (305, 212),
    (10, 240),
    (81, 264),
    (138, 278),
    (208, 267),
    (274, 282),
    (330, 249),
]


def verify(src, folder):
    if app.image_digest(src) != SOURCE:
        raise ValueError("Expected scikit-image 0.22.0 coins.png")
    if (app.H, app.W, app.CLS) != (40, 40, 1):
        raise ValueError("Use the default grid and one foreground class")
    img = cv2.imread(str(src))
    paths = [folder / "top.png", folder / "bottom.png"]
    for p, crop in zip(paths, [img[:155], img[155:]]):
        assert cv2.imwrite(str(p), crop)

    register, wait, show = cv2.setMouseCallback, cv2.waitKey, cv2.imshow
    frames = []

    def mouse(win, handler):
        nonlocal callback
        callback = handler
        register(win, handler)

    callback = None

    def record(win, frame):
        frames.append(frame[:, 640:].copy())
        show(win, frame)

    # Start with a wrong background label, then correct it before scoring.
    events = iter(
        ["d", (2, 13, 4), (1, 13, 4), (1, 31, 28), (2, 2, 2), (2, 24, 13), "v", 27]
    )

    def step(_):
        wait(40)
        event = next(events)
        if isinstance(event, tuple):
            button, y, x = event
            callback(button, x * 16 + 8, y * 16 + 8, 0, None)
            return -1
        return ord(event) if isinstance(event, str) else event

    with (
        patch.object(cv2, "setMouseCallback", mouse),
        patch.object(cv2, "waitKey", step),
        patch.object(cv2, "imshow", record),
    ):
        app.main(list(map(str, paths)))
    assert not np.array_equal(frames[2], frames[3])
    assert not np.array_equal(frames[-2], frames[-1])
    assert app.read_labels(paths[0]) == {
        (13, 4): 0,
        (31, 28): 0,
        (2, 2): 1,
        (24, 13): 1,
    }
    assert not app.read_labels(paths[1])
    print(
        "backbone",
        next(app.backbone().parameters()).device,
        "peak torch bytes",
        torch.cuda.max_memory_allocated(),
    )
    files = list(folder.glob("*.rgb-v2-*"))
    assert len(files) == 2
    stamps = [p.stat().st_mtime_ns for p in files]
    batch = app.Batch(paths)
    for mode in ("knn", "linear"):
        subprocess.run(
            [
                sys.executable,
                app.__file__,
                "--export",
                folder / mode,
                "--predictor",
                mode,
                *paths,
            ],
            check=True,
        )
        mask = cv2.imread(str(folder / mode / "bottom.png.mask.png"), 0)
        grid = batch.mask(paths[1], mode)
        assert np.array_equal(
            mask, cv2.resize(grid, (384, 148), interpolation=cv2.INTER_NEAREST)
        )
        assert [p.stat().st_mtime_ns for p in files] == stamps
        print(
            mode,
            "foreground patches",
            int((grid == 0).sum()),
            "centers",
            sum(int(mask[y - 155, x] == 0) for x, y in CENTERS),
            "gaps",
            sum(int(mask[y - 155, x] == 1) for x, y in GAPS),
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(sys.argv[1]), Path(tmp))
