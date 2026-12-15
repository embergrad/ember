"""Read the memory-mapped RGB crop shards produced by prepare.py."""

import hashlib
import json
from pathlib import Path

import numpy as np


class Dataset:
    def __init__(
        self,
        root=Path.home() / "dev/data/openimages",
        split="train",
        size=64,
        pilot=True,
    ):
        if split not in ("train", "validation", "test") or size not in (64, 128):
            raise ValueError("unknown split or size")
        if (pilot and split == "test") or (not pilot and size == 64):
            raise ValueError(
                "only the pilot has 64px crops and only the full set has test data"
            )
        root = Path(root).expanduser()
        directory = root / ("pilot" if pilot else "full")
        manifest = json.loads((root / f"{split}.json").read_text())
        self.classes = manifest["classes"]
        expected = (5000 if split == "train" else 500) * (1 if pilot else 10)
        rows = manifest["rows"][:expected]
        if len(rows) != expected or any(r["split"] != split for r in rows):
            raise ValueError("manifest split or length mismatch")
        if len(self.classes) != 20 or len({r["image"] for r in rows}) != expected:
            raise ValueError("invalid classes or repeated source image")
        self.manifest_sha256 = hashlib.sha256(
            json.dumps(
                [self.classes, rows], sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        self.images = np.load(directory / f"{split}_{size}.npy", mmap_mode="r")
        self.labels = np.load(directory / f"{split}_labels.npy", mmap_mode="r")
        if (
            self.images.shape != (expected, 3, size, size)
            or self.images.dtype != np.uint8
        ):
            raise ValueError("invalid RGB shard")
        if (
            self.labels.dtype != np.int32
            or not np.array_equal(self.labels, [r["label"] for r in rows])
            or self.labels.min() < 0
            or self.labels.max() >= len(self.classes)
        ):
            raise ValueError("labels disagree with manifest")

    def __len__(self):
        return len(self.labels)

    def batch(self, indices):
        images = np.ascontiguousarray(self.images[indices], dtype=np.float32)
        images *= np.float32(1 / 255)
        return images, np.ascontiguousarray(self.labels[indices])
