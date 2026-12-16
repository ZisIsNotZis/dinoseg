# dinoseg verification record · 2026-12-16

[Usage](../README.md) · [看板](../dashboard.html)

The baseline at 41269cbc was a GUI-only reference. Use dinoseg3.py for both
review and PNG export. The two older snapshots are historical.

## What was checked

Python 3.12.16, torch 2.15.0, OpenCV 4.11, NumPy 1.26.4, one CPU thread
per library. The local test environment reused the host NVIDIA libraries.
The local Meta checkout at 6876159 exposes a 384-dimensional ViT-S/16
constructor. Strict loading and CUDA inference succeeded. The application
imports the backbone directly to avoid unrelated hubconf dependencies and loads
the local state dictionary strictly after checking the full SHA256 digest.

## Checkpoint and environment

The official gated HF account request was rejected. The file used here is a
[public redistribution](https://huggingface.co/kshitijrajsharma/dinov3/blob/main/Readme.md)
linking the [Meta terms](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md).
Downloaded directly through hf-mirror.com without credentials. The original
filename matches the Meta code's hash prefix. The full SHA256 matches the
LFS metadata of this distribution and three other public copies. This is
not independent proof of an official full digest or an account approval.
No weights are committed.

```text
dinov3_vits16_pretrain_lvd1689m-08c60483.pth
08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d
```

## Synthetic regression checks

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

## Reproduce the real-image checks

Run from the repository root with the documented weights and default settings.
Use the original [scikit-image coins photo](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/coins.png)
and OpenCV 4.10.0 [left01](https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/left01.jpg)
and [left02](https://raw.githubusercontent.com/opencv/opencv/4.10.0/samples/data/left02.jpg).
The scripts check input hashes and work on temporary copies. On the test host:

```bash
source ~/.local/share/dinoseg/py312/bin/activate
samples="$HOME/.local/share/dinoseg/examples"
python verify_coins.py "$samples/coins.png"
python verify_board.py "$samples"
```

- RTX 5080 Laptop, PyTorch peak allocated 122,105,856 bytes in the coins
  process, excluding driver memory. The real GUI received scripted clicks,
  including correction of an intentional error, then switched modes. Four
  labels remained on the upper crop. Two new processes read the labels and
  caches unchanged. Their exports matched in-process predictions pixelwise.
  On the lower crop, nearest neighbor covered 292/1600 patches and hit 9/12
  coin centers. Linear covered 694 and hit 12/12. Both rejected 12/12
  sampled gaps. These are spot checks on one photo.
- With two foreground and three background points on left01, the target
  left02 changed scale and orientation. Against a manually approximated
  quadrilateral around the printed pattern, nearest-neighbor intersection
  over union was 35712/106966 (0.334), linear 100860/117850 (0.856).
  Removing only the 0.8 cutoff yielded 106839/133183 (0.802). This explains
  much of the undercoverage on this example while also increasing false
  positives. The default remains unchanged.

Neither example measures production performance. For industrial evaluation,
freeze the click protocol and use independent annotated images under varied
lighting. Report per-image foreground IoU and Dice including failures.

## PCA corner check

[Original and rotated inputs projected separately](pca-corners.png). Each row
shows the first three PCA components of the 40×40 L2-normalized patch grid
mapped independently to RGB by per-channel min–max scaling. The right column
uses the image rotated 180° before extraction. Input order is grape.jpg,
dog.jpg from the sibling dinov23.cpp.py example folder, then 640×640 gray
with RGB (128,128,128). Compare locations, not hues across independent fits.

For grapes the strongest corner contrast moved from top right to bottom left
(mean RGB distance to its three neighbors 86 and 84 on 8-bit channels).
The dog showed no comparable corner spike. Uniform gray still produced a
smooth spatial gradient. PCA highlights variation including position, not
foreground probability. These examples do not show a fixed corrupt corner.

## Shared PCA comparison against saved ggml output

The rotation check alone cannot establish agreement between implementations.
For dog.jpg and grape.jpg, compare the sibling example files
`<image>dinov3vit.66,65,384f` with a fresh PyTorch forward pass using the
same runner preprocessing (PIL RGB, BOX resize to 1040×1056, ImageNet
normalization). Use float32 x_norm_patchtokens before L2 normalization.
Fit three PCs on PyTorch patches per image. Apply the same mean, axes and
per-channel PyTorch ranges to both arrays, before clipping or JPEG encoding.

| Image | Mean patch cosine | Minimum patch cosine | Largest absolute corner channel difference on a 255 scale |
|---|---:|---:|---:|
| Dog | 0.9999962 | 0.9999397 | 0.1943 |
| Grapes | 0.9999964 | 0.9998111 | 0.2539 |

No visible corner discrepancy was reproduced on this pair. The saved ggml
features were read directly. This does not verify other builds, inputs or
the exact configuration of the historical report.
