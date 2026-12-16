"""Interactive patch labelling and batch mask export."""

import argparse
import hashlib
import json
import os
import sys
from functools import cache, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

H, W = (int(os.getenv(k, "40")) for k in ("EMBH", "EMBW"))
CLS = int(os.getenv("CLS", "1"))
HUB = Path(os.getenv("DINO_HUB", "dinov3"))
WEIGHTS = Path(
    os.getenv("DINO_WEIGHTS", "dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
)


def save(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)


def labels_path(path):
    return Path(f"{path}.99,3B")


def image_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def label_context(path):
    return {"sha256": image_digest(path), "CLS": CLS, "EMBH": H, "EMBW": W}


def check_context(path):
    meta = Path(f"{labels_path(path)}.json")
    context = label_context(path)
    if meta.exists() and json.loads(meta.read_text(encoding="utf8")) != context:
        raise ValueError(
            f"{path}: label context changed. Restore the image, CLS and grid or archive both label files."
        )


def read_labels(path):
    src = labels_path(path)
    points = {}
    if src.exists():
        data = src.read_bytes()
        if len(data) != 297:
            raise ValueError(f"{src}: expected 297 bytes")
        for y, x, c in np.frombuffer(data, np.uint8).reshape(99, 3).tolist():
            if (y, x, c) == (0, 0, 0):
                continue
            if (y, x, c) == (0, 0, 255):  # escape the old empty slot
                c = 0
            if y >= H or x >= W or c > CLS:
                raise ValueError(f"{src}: check CLS, EMBH and EMBW")
            points[y, x] = c
        if points:
            check_context(path)
    return points


def write_labels(path, points, expected=None):
    if len(points) > 99:
        raise ValueError("99 patches per image. Middle-click to remove a point.")
    data = np.zeros((99, 3), np.uint8)
    for i, ((y, x), c) in enumerate(points.items()):
        data[i] = y, x, 255 if (y, x, c) == (0, 0, 0) else c
    current = read_labels(path)
    if expected is not None and current != expected:
        raise ValueError(f"{path}: labels changed on disk. Reopen before editing.")
    meta = Path(f"{labels_path(path)}.json")
    if points and (not current or not meta.exists()):
        save(meta, json.dumps(label_context(path)).encode())
    save(labels_path(path), data.tobytes())


@lru_cache(4)
def image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot read {path}")
    return img


@cache
def checkpoint():
    if not WEIGHTS.is_file():
        raise ValueError(
            f"Set DINO_WEIGHTS to the approved ViT-S/16 checkpoint: {WEIGHTS}"
        )
    with WEIGHTS.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d":
        raise ValueError("Expected ViT-S/16 LVD-1689M SHA256 08c60483…344b941d")
    return digest


@cache
def backbone():
    if not (HUB / "dinov3/hub/backbones.py").is_file():
        raise ValueError("Set DINO_HUB to a local facebookresearch/dinov3 checkout")
    sys.path.insert(0, str(HUB.resolve()))
    from dinov3.hub.backbones import dinov3_vits16

    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    device = os.getenv("DINO_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    return model.requires_grad_(False).eval().to(device)


@torch.no_grad()
def extract(path):
    rgb = cv2.cvtColor(image(path), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(x, (H * 16, W * 16), mode="bilinear", antialias=True)
    x = (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    model = backbone()
    device = next(model.parameters()).device
    return (
        model.forward_features(x.to(device))["x_norm_patchtokens"][0]
        .reshape(H, W, 384)
        .half()
        .cpu()
    )


@lru_cache(16)
def features(path):
    # Separate RGB features from the historical BGR caches.
    key = image_digest(path)
    identity = f"rgb-v2-{checkpoint()}-{key}.{H},{W},384e".encode()
    dest = Path(f"{path}.rgb-v2-{checkpoint()[:12]}-{key[:16]}.{H},{W},384e")
    # A truncated or silently corrupted payload must never train a predictor.
    if dest.exists() and dest.stat().st_size == H * W * 384 * 2 + 32:
        raw = dest.read_bytes()
        if hashlib.sha256(identity + raw[32:]).digest() == raw[:32]:
            a = torch.from_numpy(
                np.frombuffer(raw, np.float16, offset=32).copy().reshape(H, W, 384)
            )
            return F.normalize(a.float(), dim=-1)
    a = extract(path)
    if not torch.isfinite(a).all() or (a == 0).all(dim=-1).any():
        raise ValueError(f"{path}: invalid patch features")
    payload = a.numpy().tobytes()
    save(dest, hashlib.sha256(identity + payload).digest() + payload)
    return F.normalize(a.float(), dim=-1)


class Batch:
    def __init__(self, paths):
        self.paths = paths
        self.points = {p: read_labels(p) for p in paths}
        self.samples = self.linear = None

    def edit(self, path, pos, label):
        points = self.points[path].copy()
        if label is None:
            points.pop(pos, None)
        else:
            points[pos] = label
        if points != self.points[path]:
            write_labels(path, points, expected=self.points[path])
            self.points[path] = points
            self.samples = self.linear = None

    def training(self):
        if self.samples is None:
            xs, ys = [], []
            for p, points in self.points.items():
                if points:
                    grid = features(p)
                    xs.extend(grid[pos].clone() for pos in points)
                    ys.extend(points.values())
            if not xs:
                raise ValueError("Click at least one patch before exporting.")
            self.samples = torch.stack(xs), torch.tensor(ys)
        return self.samples

    def logits(self, path):
        if self.linear is None:
            x, y = self.training()
            model = torch.nn.Linear(384, CLS)
            torch.nn.init.zeros_(model.weight)
            torch.nn.init.zeros_(model.bias)
            opt = torch.optim.Adam(model.parameters(), 0.2, weight_decay=1e-3)
            for _ in range(200):
                opt.zero_grad()
                F.cross_entropy(F.pad(model(x), (0, 1)), y).backward()
                opt.step()
            self.linear = model.requires_grad_(False)
        return F.pad(self.linear(features(path)), (0, 1))

    def mask(self, path, mode):
        x, y = self.training()
        if mode == "linear":
            return self.logits(path).argmax(-1).byte().numpy()
        best = torch.full((H, W), -torch.inf)
        pred = torch.full((H, W), CLS)
        for vectors, labels in zip(x.split(256), y.split(256)):
            score, idx = (features(path) @ vectors.T).max(-1)
            pred = torch.where(score > best, labels[idx], pred)
            best = torch.maximum(best, score)
        return pred.masked_fill(best < 0.8, CLS).byte().numpy()

    def sort(self):
        def confidence(p):
            return self.logits(p).softmax(-1).amax(-1).mean().item()

        self.paths.sort(key=confidence)

    def export(self, folder, mode):
        outputs = [folder / (p.name + ".mask.png") for p in self.paths]
        if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
            raise ValueError(
                "Duplicate output name or existing mask. Use distinct names and a fresh directory."
            )
        self.training()
        folder.mkdir(parents=True, exist_ok=True)
        for p, out in zip(self.paths, outputs):
            mask = cv2.resize(
                self.mask(p, mode),
                image(p).shape[1::-1],
                interpolation=cv2.INTER_NEAREST,
            )
            ok, data = cv2.imencode(".png", mask)
            if not ok:
                raise ValueError(f"Cannot encode {out}")
            with out.open("xb") as stream:
                stream.write(data)


def gui(batch):
    paths = batch.paths
    rows, cols = int(os.getenv("CVSH", "1")), int(os.getenv("CVSW", "1"))
    if min(rows, cols) < 1 or rows * cols > len(paths):
        raise ValueError("CVSH × CVSW must fit the batch")
    start = selected = 0
    modes = ["off", "knn", "linear"]
    mode = int(os.getenv("CVS", "1")) % 3
    width, height = W * 16, H * 16
    palette = np.array(
        [(40, 180, 255), (255, 170, 30), (120, 235, 70), (220, 80, 220), (0, 0, 0)],
        np.uint8,
    )
    if CLS > 4:
        hsv = np.array([[(i * 67 % 180, 190, 255) for i in range(CLS)]], np.uint8)
        palette = np.vstack([cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0], palette[-1]])
    pending = []

    def mouse(event, x, y, *_):
        if event in (1, 2, 3) and 0 <= x < cols * width and 0 <= y < rows * height:
            p = paths[start + y // height * cols + x // width]
            pending.append(
                (p, (y // 16 % H, x // 16 % W), {1: selected, 2: CLS, 3: None}[event])
            )

    def tile(p):
        img = cv2.resize(image(p), (width, height))
        if mode and any(batch.points.values()):
            mask = cv2.resize(
                batch.mask(p, modes[mode]),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            blend = cv2.addWeighted(img, 0.55, palette[mask], 0.45, 0)
            img[mask != CLS] = blend[mask != CLS]
        for (y, x), c in batch.points[p].items():
            center = x * 16 + 8, y * 16 + 8
            cv2.circle(img, center, 6, (255, 255, 255), -1)
            cv2.circle(img, center, 4, palette[c if c < CLS else -1].tolist(), -1)
        return img

    cv2.namedWindow("lb", cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback("lb", mouse)
    dirty = True
    notice = ""
    try:
        while True:
            if dirty:
                tiles = [tile(p) for p in paths[start : start + rows * cols]]
                cv2.imshow(
                    "lb",
                    np.vstack(
                        [
                            np.hstack(tiles[i : i + cols])
                            for i in range(0, len(tiles), cols)
                        ]
                    ),
                )
                cv2.setWindowTitle(
                    "lb",
                    f"{modes[mode]} | class {selected + 1} | {start + 1}/{len(paths)} | {paths[start].name} {notice}",
                )
                dirty = False
            key = cv2.waitKey(40)
            notice = ""
            while pending:
                try:
                    batch.edit(*pending.pop(0))
                except (ValueError, OSError) as exc:
                    notice = str(exc)
                    print(notice)
                dirty = True
            if key == 27 or cv2.getWindowProperty("lb", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key < 0:
                continue
            k = chr(key & 255)
            if k in "1234":
                selected = (int(k) - 1) % CLS
            elif k in "[]":
                selected = (selected + (1 if k == "]" else -1)) % CLS
            elif k == "v":
                mode = (mode + 1) % 3
            elif k == "f" and any(batch.points.values()):
                batch.sort()
                start = 0
            elif k in "qer\t":
                start += {"q": -1, "e": 1, "r": 2, "\t": -2}[k] * rows * cols
            elif k in "wsad":
                r = max(1, rows + (k == "s") - (k == "w"))
                c = max(1, cols + (k == "d") - (k == "a"))
                if r * c <= len(paths):
                    rows, cols = r, c
            start = min(max(start, 0), len(paths) - rows * cols)
            dirty = True
    finally:
        cv2.destroyAllWindows()


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--export", type=Path, metavar="DIR")
    parser.add_argument("--predictor", choices=["knn", "linear"], default="knn")
    opts = parser.parse_args(args)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    try:
        if not (1 <= CLS <= 254 and 1 <= H <= 256 and 1 <= W <= 256):
            raise ValueError("Use CLS=1..254 and EMBH, EMBW=1..256")
        if len({p.resolve() for p in opts.images}) != len(opts.images):
            raise ValueError("Pass each image only once.")
        batch = Batch(opts.images)
        if opts.export:
            batch.export(opts.export, opts.predictor)
        else:
            checkpoint()
            gui(batch)
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
