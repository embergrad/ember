"""Build separate atomic high-resolution caches from verified local JPEGs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import tempfile

import numpy as np

import data
from quality_data import HIGH_SIZES, ROOT, image_ids, resize_pair


def prepare(root, source, sizes, workers, full=False, test=False):
    _, splits = image_ids(source)
    for split in ("test",) if test else ("validation", "train"):
        ids = splits[split]
        if split == "train" and not full:
            ids = ids[:8192]
        folder = root / split
        meta = json.loads((folder / "manifest.json").read_bytes())
        if ids != meta["ids"][: len(ids)]:
            raise ValueError("Cache ID order differs from local annotations")
        n = len(ids)
        pending = [
            s for s in dict.fromkeys(sizes) if not (folder / f"{s}-{n}").exists()
        ]
        if not pending:
            continue
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            arrays = {}
            for size in pending:
                target = stage / str(size)
                target.mkdir()
                arrays[size] = np.lib.format.open_memmap(
                    target / "images.npy",
                    mode="w+",
                    dtype=np.uint8,
                    shape=(n, 3, size, size),
                )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, n, 64):
                    paths = [
                        source / "cache" / split / (key + ".jpg")
                        for key in ids[start : start + 64]
                    ]
                    for j, frames in enumerate(
                        pool.map(partial(resize_pair, sizes=pending), paths), start
                    ):
                        for size, frame in zip(pending, frames, strict=True):
                            arrays[size][j] = frame
                    if start % 1024 == 0:
                        print(split, start + len(paths), "/", n, flush=True)
            arrays.clear()
            for size in pending:
                target = stage / str(size)
                (target / "sha256").write_text(
                    data.checksum(target / "images.npy") + "\n"
                )
                target.rename(folder / f"{size}-{n}")
                print("Prepared", split, size, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=data.SOURCE)
    p.add_argument(
        "--sizes", nargs="+", type=int, choices=HIGH_SIZES, default=HIGH_SIZES
    )
    p.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument("--test", action="store_true")
    a = p.parse_args()
    prepare(a.root, a.source, a.sizes, a.workers, a.full, a.test)
