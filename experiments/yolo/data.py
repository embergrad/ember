"""Local-only OI-20 image and box preparation for single-scale detection."""

import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

SOURCE = Path.home() / "dev/data/openimages"
ROOT = SOURCE / "yolo"
COUNTS = {"train": 8192, "validation": 1024, "test": 1024}
SIZE, GRID = 128, 8
# Digests of the classification manifests and official box metadata.
IDS = {
    "train": "9bad584d4817fe99a48c7adc325c837a81e956b35767cd9313af64f67451ebf4",
    "validation": "3cedea6dccbe2ef631eca227982ed1a4d0548bee748ff76cc91dc904e00215b5",
    "test": "1c27d32e15e8ddf12d0533129c0479fc71b379e2b9ef8f306b05027a3380d32e",
}
CSV = {
    "classes": ("oidv7-class-descriptions-boxable.csv", "xefLa4XQU5shBdstGXRoHw=="),
    "validation": ("validation-annotations-bbox.csv", "xeggDfEp6mhn6RPosh/KuQ=="),
    "test": ("test-annotations-bbox.csv", "HMBYpwA7TnPUdkInbpsSOw=="),
    "train": ("oidv6-train-annotations-bbox.csv", "PD5wz6uldX6lwmBLGcrDsg=="),
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(source):
    seen = set()
    splits = {}
    names = None
    for split, n in COUNTS.items():
        path = source / f"{split}.json"
        if checksum(path) != IDS[split]:
            raise ValueError(f"Unexpected OI-20 manifest {path}")
        meta = json.loads(path.read_bytes())
        if names is None:
            names = meta["classes"]
        rows = meta["rows"][:n]
        ids = [r["image"] for r in rows]
        if (
            len(set(ids)) != n
            or seen.intersection(ids)
            or meta["classes"] != names
            or any(r["split"] != split for r in rows)
        ):
            raise ValueError(f"Non-disjoint or malformed split {split}")
        seen.update(ids)
        splits[split] = ids
    return names, splits


def metadata(source, key):
    name, md5 = CSV[key]
    p = source / "metadata" / name
    with p.open("rb") as f:
        digest = hashlib.file_digest(f, lambda: hashlib.md5(usedforsecurity=False))
    if base64.b64encode(digest.digest()).decode() != md5:
        raise ValueError(f"Unexpected Open Images file {p}")
    return p


def read_boxes(path, ids, codes):
    found = {k.encode(): set() for k in ids}
    with path.open("rb") as f:
        next(f)
        for line in f:
            if line[:16] not in found:
                continue
            fields = line.rstrip().split(b",", 13)
            key = fields[2]
            if key not in codes or fields[3] != b"1" or fields[10:13] != [b"0"] * 3:
                continue
            x0, x1, y0, y1 = map(float, fields[4:8])
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Invalid source box")
            if min(x1 - x0, y1 - y0) * SIZE >= 2:
                found[fields[0]].add((codes[key], x0, y0, x1, y1))
    boxes = [sorted(found[i.encode()]) for i in ids]
    if not all(boxes):
        raise ValueError("Missing selected annotation")
    return boxes


def read_image(path):
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != path.with_suffix(".sha256").read_text().strip()
    ):
        raise ValueError(f"Bad JPEG checksum for {path}")
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return np.asarray(rgb).transpose(2, 0, 1)


def prepare(source, root, workers):
    names, splits = sources(source)
    with metadata(source, "classes").open(newline="") as f:
        codes = {k.encode(): names.index(v) for k, v in csv.reader(f) if v in names}
    if set(codes.values()) != set(range(20)):
        raise ValueError("Invalid OI-20 class map")
    root.mkdir(exist_ok=True, parents=True)
    for split, ids in splits.items():
        folder = root / split
        if folder.exists():
            print("Already present", folder)
            continue
        boxes = read_boxes(metadata(source, split), ids, codes)
        print(split, len(ids), sum(map(len, boxes)), "boxes", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            path = stage / "images.npy"
            images = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.uint8, shape=(len(ids), 3, SIZE, SIZE)
            )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(ids), 256):
                    paths = [
                        source / "cache" / split / (i + ".jpg")
                        for i in ids[start : start + 256]
                    ]
                    for j, im in enumerate(pool.map(read_image, paths), start):
                        images[j] = im
                    if start % 1024 == 0:
                        print(split, start + len(paths), flush=True)
            del images
            manifest = dict(
                version=1,
                split=split,
                source_sha256=IDS[split],
                classes=names,
                ids=ids,
                boxes=boxes,
                images_sha256=checksum(path),
            )
            (stage / "manifest.json").write_text(
                json.dumps(manifest, separators=(",", ":")) + "\n"
            )
            stage.rename(folder)
        print("Prepared", folder, flush=True)


def encode(boxes, classes=20):
    """Keep the largest centered object in a cell, breaking ties lexicographically."""
    y = np.zeros((len(boxes), 5 + classes, GRID, GRID), dtype=np.float32)
    for i, items in enumerate(boxes):
        seen = set()
        for cls, x0, y0, x1, y1 in sorted(
            items, key=lambda b: (-(b[3] - b[1]) * (b[4] - b[2]), *b)
        ):
            if not (
                int(cls) == cls
                and 0 <= cls < classes
                and 0 <= x0 < x1 <= 1
                and 0 <= y0 < y1 <= 1
            ):
                raise ValueError("Invalid detection target")
            x, yc = (x0 + x1) * GRID / 2, (y0 + y1) * GRID / 2
            col, row = int(x), int(yc)
            if (row, col) in seen:
                continue
            seen.add((row, col))
            y[i, :5, row, col] = (
                1,
                x - col,
                yc - row,
                np.sqrt(x1 - x0),
                np.sqrt(y1 - y0),
            )
            y[i, 5 + int(cls), row, col] = 1
    return y


def weights(targets):
    positive = targets[:, :1]
    count = positive.sum(axis=(2, 3), keepdims=True)
    obj = positive / np.maximum(count, 1)
    w = np.empty_like(targets)
    w[:, :1] = obj + (1 - positive) / np.maximum(GRID * GRID - count, 1)
    w[:, 1:5] = 5 * obj
    w[:, 5:] = obj
    return w


class Dataset:
    def __init__(self, split, root=ROOT):
        if split not in COUNTS:
            raise ValueError("Unknown split")
        folder = Path(root) / split
        raw = (folder / "manifest.json").read_bytes()
        meta = json.loads(raw)
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.ids = meta["ids"]
        self.classes = meta["classes"]
        self.split = split
        n = COUNTS[split]
        if (
            meta["version"] != 1
            or meta["split"] != split
            or meta["source_sha256"] != IDS[split]
            or len(self.ids) != n
            or len(set(self.ids)) != n
            or len(self.classes) != 20
            or len(set(self.classes)) != 20
            or len(meta["boxes"]) != n
            or not all(meta["boxes"])
        ):
            raise ValueError("Malformed detection manifest")
        path = folder / "images.npy"
        if checksum(path) != meta["images_sha256"]:
            raise ValueError("Image shard checksum mismatch")
        self.images = np.load(path, mmap_mode="r")
        if self.images.shape != (n, 3, SIZE, SIZE) or self.images.dtype != np.uint8:
            raise ValueError("Invalid detection image array")
        self.targets = encode(meta["boxes"])
        self.weights = weights(self.targets)
        self.boxes = [np.asarray(b, dtype=np.float32) for b in meta["boxes"]]

    def __len__(self):
        return len(self.ids)

    def batch(self, indices):
        x = np.ascontiguousarray(self.images[indices], dtype=np.float32)
        if x.ndim != 4 or not len(x):
            raise ValueError("Expected a nonempty batch")
        x *= np.float32(1 / 255)
        return (
            x,
            np.ascontiguousarray(self.targets[indices]),
            np.ascontiguousarray(self.weights[indices]) / np.float32(len(x)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    prepare(args.source, args.root, args.workers)
    names, splits = sources(args.source)
    for split in COUNTS:
        dataset = Dataset(split, args.root)
        if dataset.ids != splits[split] or dataset.classes != names:
            raise ValueError(f"Wrong image IDs or names for {split}")
        print(
            split,
            len(dataset),
            sum(map(len, dataset.boxes)),
            int(dataset.targets[:, 0].sum()),
            dataset.manifest_sha256,
        )


if __name__ == "__main__":
    main()
