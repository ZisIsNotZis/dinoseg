# dinoseg verification record · 2026-12-16

[Usage](../README.md) · [看板](../dashboard.html)

The baseline at 41269cbc was a GUI-only reference. Use dinoseg3.py for both
review and PNG export. The two older snapshots are historical.

## What was checked

Python 3.12.16, torch 2.15.0, OpenCV 4.11, NumPy 1.26.4, one CPU thread
per library. The temporary test environment reused the host NVIDIA libraries.
The local Meta checkout at 6876159 exposes a 384-dimensional ViT-S/16
constructor. Construction with pretrained=False succeeded. The application
imports the backbone directly to avoid unrelated hubconf dependencies and loads
the local state dictionary strictly after checking the SHA256 prefix 08c60483.
The prefix is a variant check, not proof of permission or provenance.

Run `python -m unittest -v` with default settings. With a desktop,
`DINO_TEST_WINDOW=1 python -m unittest -v` uses a real OpenCV window with
injected callbacks and keys. Both use temporary images and controlled features.
The fixture swaps two orthogonal vectors between left and right halves. A
position-only predictor would fail. Both predictors transferred labels to the
opposite side, and the tests checked all pixels in the 31×61 target PNG.
After the GUI closes, a fresh Python process calls the linear export entry
point with the fixture checkpoint identity and extraction disabled. It reads
the two disk caches and the saved clicks, then the parent checks the entire
target mask. This rules out accidental reuse of in-memory training data.
Further checks cover RGB normalization with a stub, edit invalidation, class
count 7, origin encoding, 99 points, malformed files, cache reuse and refusal
to overwrite outputs. The nine tests also cover label metadata migration, context mismatches, external edits and automatic repair of truncated or altered caches. The edit check detects prior changes but does not lock out simultaneous writers. No physical mouse input or browser inspection.

## Interpretation and remaining test

RGB inputs are resized to 640×640 by default and normalized with ImageNet
statistics. One nearest labelled vector wins at cosine ≥0.8. Below that
threshold the patch becomes background. The linear probe fits 200 Adam steps
with a fixed zero background logit. Include negative points to constrain it.
Both modes resize discrete patch IDs by nearest neighbor. Thin defects,
mixed patches and changes in lighting may defeat transfer. Confidence ranks
images for review and is not a calibrated probability of correctness.

No approved checkpoint was located. The configured reachable service listed
only Qwen4-35B-A3B. No remote image submission or pretrained inference took
place. The original local PyTorch path remains in the script. Running it for
project experiments requires resolving the API-only constraint or providing a
compatible approved feature endpoint. No API client is currently used.

When available, use two writable public images with the same object in
different positions. Record source, checkpoint hash, grid and clicks. Verify
both overlays on the untouched target, correct a false positive, reopen and
compare exported IDs. For accuracy, freeze the click protocol before scoring
held-out annotated images. Report foreground IoU and Dice by image, including
empty cases and failures. No accuracy or production-readiness claim follows
from the fixture.
