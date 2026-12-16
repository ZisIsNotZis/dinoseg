English | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="assets/logo.svg" alt="dinoseg — click-to-label segmentation" width="480">
</p>

# dinoseg

Label foreground and background on a few images and propagate patch labels across a batch using frozen DINOv3 features. This research tool targets recurring patterns in industrial inspection. Tested on public photographs. Industrial accuracy remains unmeasured.

[Dashboard in Chinese](dashboard.html) · [Evidence and limits](docs/project-status.md)

## Quick start

Use Python 3.12, writable copies of images and an authorized ViT-S/16 LVD-1689M checkpoint from [Meta](https://github.com/facebookresearch/dinov3). Place it at the path below. Skip creation or cloning for existing installations. The window requires a desktop.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision opencv-python numpy
git clone https://github.com/facebookresearch/dinov3.git dinov3
export DINO_HUB="$PWD/dinov3"
export DINO_WEIGHTS="$PWD/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
python dinoseg3.py a.jpg b.jpg
```

Feature extraction uses CUDA when available. Set `DINO_DEVICE=cpu` to force CPU. Press v to compare linear predictions if nearest neighbors miss large regions. See the [verification record](docs/project-status.md) for the exact checkpoint digest and photo tests.

## Review

Left-click foreground, right-click background and middle-click to erase. Clicking a patch again replaces its label. Mark both kinds, inspect another image and correct errors. White rims identify manual points. Each edit saves immediately.

| Key | Action |
|---|---|
| 1–4 or [ and ] | Select modulo class count or cycle through all classes |
| v | Nearest neighbor → linear → image with points |
| f | Review lowest mean maximum linear probability first |
| w / s and a / d | Decrease or increase rows and columns |
| q / e and Tab / r | Back or forward one and two pages |
| Esc | Exit |

## Headless export

Include both labelled references and targets. At least one point is required. The window and export share predictors.

```bash
python dinoseg3.py --export masks --predictor knn a.jpg b.jpg
python dinoseg3.py --export probes --predictor linear a.jpg b.jpg
```

Each output such as `masks/b.jpg.mask.png` is an original-size uint8 single-channel ID map. UI class 1 maps to 0 and background to `CLS` (default 1). It looks nearly black in a viewer. Duplicate names and existing files are rejected. Interrupted batches may leave files. Retry in a fresh directory.

## On-disk contract

- `CLS=1..254`. Patch rows and columns `EMBH`, `EMBW` default to 40 each with 16×16 patches. Window rows and columns `CVSH`, `CVSW` default to 1.
- `<image>.99,3B` stores 99 uint8 (row, column, class) triples. Zero triples are empty. (0,0,255) encodes class index zero at the origin, unreadable by older scripts. Keep class count, grid and image content fixed for existing labels. New labels include a companion `.99,3B.json` with the image SHA256, class count and grid. Copy or archive both files together. A mismatch blocks reuse. Verify legacy settings manually before editing older files without metadata. The first edit records the current settings. Use one editor at a time.
- `<image>.rgb-v2-weightDigest-imageDigest.40,40,384e` stores a 32-byte checksum followed by disposable float16 features. Damaged caches are rebuilt. Legacy BGR caches are ignored. Restart when inputs change.

Run `python -m unittest -v` for synthetic checks. Earlier scripts are historical. Version 2 lacks util.py. See [contributing](CONTRIBUTING.md).

## Related work

Same author, same checkpoint lineage as the `dino.py` project (DINO features for machine vision), but **no shared code and no runtime dependency**. `dino.py` runs DINOv2/v3 forward passes in pure `ggml`/GGUF; `dinoseg` runs DINOv3 through PyTorch `torch.hub` and builds an interactive labeller on top.

## License

GNU AGPL-3.0-only, copyright © ZisIsNotZis. See [`LICENSE`](LICENSE).
