"""Expand detection to cached OI-20 frames and fill fixed-size training batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import data

ROOT = data.SOURCE / "yolo-family"
BASE_SIZES = (128, 160)
HIGH_SIZES = (256, 320, 448)
SIZES = BASE_SIZES + HIGH_SIZES
COUNTS = dict(data.COUNTS, train=50000)
SMALL = 0.04

# Independent of Pillow or JPEG decoder version. Includes every ID and box.
ANNOTATIONS = {
    "train": "1e130ea97fa0ac312d7ecad57ea45b19d32df10422d6efcd8d4ca4a32168033f",
    "validation": "8d7a32feef606124fcf124e76d3b17f5726892e836042bf389acad884da3f2c7",
    "test": "f1433899f615b8180987e36ea54f861de828c9a810e455d4887bc25a49ee39e9",
}


def resize_pair(path, sizes=BASE_SIZES):
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != path.with_suffix(".sha256").read_text().strip()
    ):
        raise ValueError(f"Bad JPEG checksum for {path}")
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        return [
            np.asarray(rgb.resize((s, s), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
            for s in sizes
        ]


def image_ids(source):
    names, splits = data.sources(source)
    rows = json.loads((source / "train.json").read_bytes())["rows"]
    splits["train"] = [r["image"] for r in rows]
    if any(len(splits[k]) != v for k, v in COUNTS.items()) or len(
        set().union(*splits.values())
    ) != sum(COUNTS.values()):
        raise ValueError("Invalid detection split membership")
    return names, splits


def prepare(source, root, workers):
    names, splits = image_ids(source)
    with data.metadata(source, "classes").open(newline="") as f:
        codes = {k.encode(): names.index(v) for k, v in csv.reader(f) if v in names}
    root.mkdir(exist_ok=True, parents=True)
    for split in ("validation", "test", "train"):
        ids = splits[split]
        folder = root / split
        if folder.exists():
            print("Already present", folder)
            continue
        boxes = data.read_boxes(data.metadata(source, split), ids, codes)
        print(split, len(ids), sum(map(len, boxes)), "boxes", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            arrays = [
                np.lib.format.open_memmap(
                    stage / f"{s}.npy",
                    mode="w+",
                    dtype=np.uint8,
                    shape=(len(ids), 3, s, s),
                )
                for s in BASE_SIZES
            ]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(ids), 256):
                    paths = [
                        source / "cache" / split / (i + ".jpg")
                        for i in ids[start : start + 256]
                    ]
                    for j, ims in enumerate(pool.map(resize_pair, paths), start):
                        for images, im in zip(arrays, ims, strict=True):
                            images[j] = im
                    if start % 4096 == 0:
                        print(split, start + len(paths), flush=True)
            del images, arrays
            hashes = {str(s): data.checksum(stage / f"{s}.npy") for s in BASE_SIZES}
            manifest = dict(
                version=2,
                split=split,
                source_sha256=data.IDS[split],
                classes=names,
                ids=ids,
                boxes=boxes,
                images_sha256=hashes,
            )
            (stage / "manifest.json").write_text(
                json.dumps(manifest, separators=(",", ":")) + "\n"
            )
            stage.rename(folder)
        print("Prepared", folder, flush=True)


def grids(size, multiscale):
    if size not in SIZES:
        raise ValueError(f"Expected size in {SIZES}")
    return (size // 8, size // 16) if multiscale else (size // 16,)


def layout(size, multiscale):
    g = grids(size, multiscale)
    return (25, 1, sum(v * v for v in g)) if multiscale else (25, g[0], g[0])


def transform(image, boxes, mirror, window):
    """Translate a square crop, then sample at output pixel centers."""
    size = image.shape[-1]
    span, dx, dy = map(int, window)
    left = (size - span) // 2 + dx
    top = (size - span) // 2 + dy
    retained = []
    for label, x, y, r, b in boxes:
        if mirror:
            x, r = 1 - r, 1 - x
        x, r = (x * size - left) / span, (r * size - left) / span
        y, b = (y * size - top) / span, (b * size - top) / span
        area = (r - x) * (b - y)
        x, y, r, b = max(0, x), max(0, y), min(1, r), min(1, b)
        if x < r and y < b and (r - x) * (b - y) >= area * 0.5:
            retained.append([int(label), x, y, r, b])
    if not retained:
        return image, boxes
    centers = ((2 * np.arange(size) + 1) * span) // (2 * size)
    xs = centers + left
    ys = centers + top
    cols = np.clip(xs, 0, size - 1)
    if mirror:
        cols = size - 1 - cols
    linear = np.clip(ys, 0, size - 1)[:, None] * size + cols
    cropped = np.take(image.reshape(3, -1), linear, axis=1, mode="clip")
    cropped[:, (ys < 0) | (ys >= size), :] = 114
    cropped[:, :, (xs < 0) | (xs >= size)] = 114
    return cropped, retained


def sparse(boxes, size, multiscale, flip, assignment=False):
    """One largest object per cell. Recompute mirrored centers even at grid boundaries."""
    if assignment and not multiscale:
        raise ValueError("Cross-scale assignment requires two heads")
    scales = grids(size, multiscale)
    entries = []
    offsets = [0]
    for items in boxes:
        cells = set()
        collisions = []
        for cls, x0, y0, x1, y1 in sorted(
            items, key=lambda b: (-(b[3] - b[1]) * (b[4] - b[2]), *b)
        ):
            if (
                type(cls) is not int
                or not 0 <= cls < 20
                or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)
            ):
                raise ValueError("Invalid annotation")
            w, h = x1 - x0, y1 - y0
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            if flip:
                x = 1 - x
            large = multiscale and w * h >= SMALL
            if assignment:
                # First reserve every primary cell, then try the other scale
                # for displaced boxes without evicting any primary target.
                other = scales[1 - int(large)]
                ox, oy = x * other, y * other
                alt = (0 if large else scales[0] ** 2) + int(oy) * other + int(ox)
            scale = scales[int(large)]
            x *= scale
            y *= scale
            cell = (scales[0] ** 2 if large else 0) + int(y) * scale + int(x)
            if cell not in cells:
                row = (cell, cls, x - int(x), y - int(y), w**0.5, h**0.5)
                entries.append((*row, alt) if assignment else row)
                cells.add(cell)
            elif assignment:
                collisions.append(
                    (alt, cls, ox - int(ox), oy - int(oy), w**0.5, h**0.5, cell)
                )
        for row in collisions:
            if row[0] not in cells:
                entries.append(row)
                cells.add(row[0])
        offsets.append(len(entries))
    return np.asarray(entries, dtype=np.float32), np.asarray(offsets, dtype=np.int64)


class Dataset:
    _loader = None

    def __init__(
        self,
        split,
        root=ROOT,
        size=128,
        count=None,
        seed=42,
        augment=False,
        multiscale=False,
        assignment=False,
        geometric=False,
    ):
        if split not in COUNTS or (augment and split != "train"):
            raise ValueError("Augmentation is training-only")
        if geometric and not augment:
            raise ValueError("Geometric augmentation requires augment=True")
        self.size = size
        self.shape = layout(size, multiscale)
        self.multiscale = multiscale
        self.assignment = assignment
        self.geometric = geometric
        self.seed = seed
        self.augment = augment
        self.split = split
        n = COUNTS[split] if count is None else count
        if (
            type(n) is not int
            or not 1 <= n <= COUNTS[split]
            or (split != "train" and n != COUNTS[split])
        ):
            raise ValueError("Use full validation and test splits")
        folder = Path(root) / split
        path = folder / f"{size}.npy"
        meta = json.loads((folder / "manifest.json").read_bytes())
        payload = json.dumps(
            {k: v for k, v in meta.items() if k != "images_sha256"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        if hashlib.sha256(payload).hexdigest() != ANNOTATIONS[split]:
            raise ValueError("Detection annotation checksum mismatch")
        if (
            meta["version"] != 2
            or meta["split"] != split
            or meta["source_sha256"] != data.IDS[split]
            or len(meta["ids"]) != COUNTS[split]
            or len(set(meta["ids"])) != COUNTS[split]
            or len(meta["classes"]) != 20
            or len(set(meta["classes"])) != 20
            or len(meta["boxes"]) != COUNTS[split]
            or not all(meta["boxes"])
        ):
            raise ValueError("Malformed detection manifest")
        self.ids = meta["ids"][:n]
        self.classes = meta["classes"]
        boxes = meta["boxes"][:n]
        if geometric:
            self._annotations = boxes
        if size in HIGH_SIZES:
            length = 8192 if split == "train" and n <= 8192 else COUNTS[split]
            cache = folder / f"{size}-{length}"
            path = cache / "images.npy"
            image_hash = (cache / "sha256").read_text().strip()
        else:
            image_hash = meta["images_sha256"][str(size)]
        if data.checksum(path) != image_hash:
            raise ValueError("Image checksum mismatch")
        self.images = np.load(path, mmap_mode="r")[:n]
        if self.images.shape != (n, 3, size, size) or self.images.dtype != np.uint8:
            raise ValueError("Unexpected image layout")
        self.boxes = [np.asarray(b, dtype=np.float32) for b in boxes]
        self._targets = [sparse(boxes, size, multiscale, False, assignment)]
        if augment and not geometric:
            self._targets.append(sparse(boxes, size, multiscale, True, assignment))
        self.positives = len(self._targets[0][0])
        self._epoch = None
        self.loader_info = dict(backend="numpy", workers=1)
        if "OI_LOADER_LIB" in os.environ:
            from quality_loader import Loader

            self._loader = Loader(os.environ["OI_LOADER_LIB"], boxes)
            self.loader_info = self._loader.info
        fingerprint = dict(
            version=2,
            split=split,
            size=size,
            classes=self.classes,
            ids=self.ids,
            boxes=boxes,
            images_sha256=image_hash,
        )
        self.manifest_sha256 = hashlib.sha256(
            json.dumps(fingerprint, separators=(",", ":")).encode()
        ).hexdigest()

    def __len__(self):
        return len(self.ids)

    def close(self):
        """Release optional worker threads after the last batch."""
        if self._loader is not None:
            self._loader.close()

    def fill(self, indices, x, y, weights, epoch=0):
        indices = np.asarray(indices)
        n = len(indices)
        if (
            not n
            or indices.ndim != 1
            or indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= len(self)
            or epoch < 0
        ):
            raise ValueError("Expected a nonempty vector of valid image indices")
        if (
            x.shape != (n, 3, self.size, self.size)
            or y.shape != (n, *self.shape)
            or weights.shape != y.shape
            or not all(
                a.flags.c_contiguous and a.dtype == np.float32 for a in (x, y, weights)
            )
        ):
            raise ValueError("Expected contiguous float32 batch buffers")
        flip = np.zeros(n, dtype=bool)
        if self._loader is not None:
            indices = np.require(indices, dtype=np.int64, requirements=["C", "A"])
        targets = self._targets
        rows_in_cache = indices
        if self.augment and epoch > 0:
            if self._epoch != epoch:
                rng = np.random.default_rng([self.seed, epoch, 177])
                self._random = rng.random((len(self), 2), dtype=np.float32)
                if self.geometric:
                    drift = self.size // 16
                    self._windows = rng.integers(
                        [self.size - 3 * drift, -drift, -drift],
                        [self.size + 1, drift + 1, drift + 1],
                        size=(len(self), 3),
                    )
                self._epoch = epoch
            random = self._random[indices]
            flip = random[:, 0] < 0.5
            gain = (0.8 + 0.4 * random[:, 1]).reshape(n, 1, 1, 1)
            if self._loader is not None:
                return self._loader.fill(
                    self,
                    indices,
                    x,
                    y,
                    weights,
                    flip,
                    gain.reshape(n) * (1 / 255),
                    self._windows[indices] if self.geometric else None,
                )
            if self.geometric:
                raw = np.empty(x.shape, dtype=np.uint8)
                boxes = []
                for j, idx in enumerate(indices):
                    raw[j], labels = transform(
                        self.images[idx],
                        self._annotations[idx],
                        flip[j],
                        self._windows[idx],
                    )
                    boxes.append(labels)
                targets = [
                    sparse(boxes, self.size, self.multiscale, False, self.assignment)
                ]
                rows_in_cache = np.arange(n)
                flip.fill(False)
            else:
                raw = self.images[indices]
                raw[flip] = raw[flip, :, :, ::-1]
            np.multiply(raw, gain * (1 / 255), out=x)
            np.minimum(x, 1, out=x)
        else:
            if self._loader is not None:
                return self._loader.fill(
                    self, indices, x, y, weights, flip, np.full(n, 1 / 255, np.float32)
                )
            np.multiply(self.images[indices], np.float32(1 / 255), out=x)
        out = y.reshape(n, 25, -1)
        w = weights.reshape(n, 25, -1)
        out.fill(0)
        w.fill(0)
        for flipped, (entries, offsets) in enumerate(targets):
            batch = np.flatnonzero(flip == flipped)
            if not len(batch):
                continue
            rows = rows_in_cache[batch].astype(np.int64)
            starts = offsets[rows]
            counts = offsets[rows + 1] - starts
            w[batch, 0, :] = (1 / np.maximum(1, out.shape[-1] - counts))[:, None]
            samples = np.repeat(batch, counts)
            positions = np.repeat(
                starts - (np.cumsum(counts) - counts), counts
            ) + np.arange(len(samples))
            target = entries[positions]
            cell = target[:, 0].astype(np.intp)
            label = target[:, 1].astype(np.intp)
            out[samples, 0, cell] = 1
            out[samples, 1:5, cell] = target[:, 2:6]
            out[samples, 5 + label, cell] = 1
            if self.assignment:
                # Alternate centers are plausible duplicates. Upweight only
                # unoccupied negatives, once per cell, preserving unit mass.
                alt = target[:, 6].astype(np.intp)
                background = 1 - out[batch, 0, :]
                w[batch, 0, :] = background
                w[samples, 0, alt] = 4 * (1 - out[samples, 0, alt])
                w[batch, 0, :] /= np.maximum(
                    1, w[batch, 0, :].sum(axis=1, keepdims=True)
                )
            positive = np.repeat(1 / np.maximum(1, counts).astype(np.float32), counts)
            w[samples, 0, cell] = positive
            w[samples, 1:5, cell] = 5 * positive[:, None]
            w[samples, 5:, cell] = positive[:, None]
        weights /= np.float32(n)

    def batch(self, indices, epoch=0):
        n = len(indices)
        x = np.empty((n, 3, self.size, self.size), np.float32)
        y = np.empty((n, *self.shape), np.float32)
        w = np.empty_like(y)
        self.fill(indices, x, y, w, epoch)
        return x, y, w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=data.SOURCE)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    args = p.parse_args()
    prepare(args.source, args.root, args.workers)
    names, splits = image_ids(args.source)
    for split in COUNTS:
        for size in BASE_SIZES:
            ds = Dataset(split, args.root, size)
            if ds.ids != splits[split] or ds.classes != names:
                raise ValueError("Wrong image IDs or names")
            print(
                split,
                size,
                len(ds),
                sum(map(len, ds.boxes)),
                ds.positives,
                ds.manifest_sha256,
            )
