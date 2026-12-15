"""Build the bounded OI-20 classification subset from Open Images box annotations."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from loader import Dataset

ROOT = Path.home() / "dev/data/openimages"
CLASSES = [
    "Dog",
    "Cat",
    "Horse",
    "Bird",
    "Dessert",
    "Car",
    "Bicycle",
    "Truck",
    "Motorcycle",
    "Fixed-wing aircraft",
    "Chair",
    "Bottle",
    "Footwear",
    "Table",
    "Dress",
    "Flower",
    "Tree",
    "Building",
    "Boat",
    "Window",
]
SOURCES = {
    "classes": ("v7/oidv7-class-descriptions-boxable.csv", "xefLa4XQU5shBdstGXRoHw=="),
    "validation": ("v5/validation-annotations-bbox.csv", "xeggDfEp6mhn6RPosh/KuQ=="),
    "test": ("v5/test-annotations-bbox.csv", "HMBYpwA7TnPUdkInbpsSOw=="),
    "train": ("v6/oidv6-train-annotations-bbox.csv", "PD5wz6uldX6lwmBLGcrDsg=="),
}
TOTAL = {"train": 50000, "validation": 5000, "test": 5000}
EXPECTED = {
    "train": "9bad584d4817fe99a48c7adc325c837a81e956b35767cd9313af64f67451ebf4",
    "validation": "3cedea6dccbe2ef631eca227982ed1a4d0548bee748ff76cc91dc904e00215b5",
    "test": "1c27d32e15e8ddf12d0533129c0479fc71b379e2b9ef8f306b05027a3380d32e",
}
PILOT = {"train": 5000, "validation": 500}


def annotation(directory, key):
    directory.mkdir(parents=True, exist_ok=True)
    name, expected = SOURCES[key]
    file = directory / Path(name).name
    part = file.with_suffix(".csv.part")
    source = file
    if not file.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "-C",
                "-",
                "-o",
                str(part),
                "https://storage.googleapis.com/openimages/" + name,
            ],
            check=True,
        )
        source = part
    with source.open("rb") as stream:
        checksum = hashlib.file_digest(
            stream, lambda: hashlib.md5(usedforsecurity=False)
        ).digest()
    if base64.b64encode(checksum).decode() != expected:
        invalid = source.with_name(f"{source.name}.{time.time_ns()}.invalid")
        source.rename(invalid)
        raise ValueError(
            f"Corrupt metadata kept at {invalid}. Rerun manifest to retry."
        )
    if source == part:
        part.replace(file)
    return file


def candidates(path, labels):
    # Numeric Open Images box CSV contains no quoted fields. Ignore V6 click coordinates.
    groups = {name: {} for name in CLASSES}
    with path.open("rb") as f:
        header = next(f).decode().strip().split(",")
        if (
            header[:13]
            != "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside".split(
                ","
            )
        ):
            raise ValueError("Unexpected box schema")
        for line in f:
            image, _, label, rest = line.split(b",", 3)
            if label not in labels:
                continue
            fields = rest.rstrip().split(b",", 10)
            if fields[0] != b"1" or fields[7:10] != [b"0"] * 3:
                continue
            x0, x1, y0, y1 = map(float, fields[1:5])
            w, h = x1 - x0, y1 - y0
            if not (
                0 <= x0 < x1 <= 1
                and 0 <= y0 < y1 <= 1
                and min(w, h) >= 0.08
                and w * h >= 0.02
            ):
                continue
            group = groups[labels[label]]
            box = (w * h, x0, y0, x1, y1)
            if image not in group or box > group[image]:
                group[image] = box
    return groups


def class_map(path):
    with path.open(newline="") as f:
        labels = {
            code.encode(): name for code, name in csv.reader(f) if name in CLASSES
        }
    if set(labels.values()) != set(CLASSES):
        raise ValueError(set(CLASSES) - set(labels.values()))
    return labels


def select(groups, split, limit, excluded):
    # Process scarce classes first in each round. Each prefix stays as
    # balanced as the remaining unique images permit.
    order = sorted(range(len(CLASSES)), key=lambda i: len(groups[CLASSES[i]]))
    ranked = [
        iter(sorted(groups[n], key=lambda k: hashlib.sha256(b"oi20-42:" + k).digest()))
        for n in CLASSES
    ]
    selected = []
    while len(selected) < limit:
        start = len(selected)
        for label in order:
            image = next((k for k in ranked[label] if k not in excluded), None)
            if image is None:
                continue
            excluded.add(image)
            selected.append(
                {
                    "split": split,
                    "image": image.decode(),
                    "label": label,
                    "box": groups[CLASSES[label]][image][1:],
                }
            )
            if len(selected) == limit:
                break
        if start == len(selected):
            raise ValueError(f"{split} ran out after {len(selected)} distinct images")
    return selected


def make_manifest(root, split):
    directory = root / "metadata"
    labels = class_map(annotation(directory, "classes"))
    groups = candidates(annotation(directory, split), labels)
    rows = select(groups, split, TOTAL[split], set())
    counts = {n: 0 for n in CLASSES}
    for r in rows:
        counts[CLASSES[r["label"]]] += 1
    print(split, counts, flush=True)
    data = {"classes": CLASSES, "counts": counts, "rows": rows}
    write_json(root / (split + ".json"), data)


def write_json(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    temp.replace(path)


local = threading.local()


def crop(root, row):
    image = row["image"]
    split = row["split"]
    if split not in TOTAL or not re.fullmatch("[0-9a-f]{16}", image):
        raise ValueError("Invalid source image path")
    import requests

    cache = root / "cache" / split
    path = cache / (image + ".jpg")
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(5):
        try:
            if path.exists():
                raw = path.read_bytes()
                if (
                    hashlib.sha256(raw).hexdigest()
                    != path.with_suffix(".sha256").read_text()
                ):
                    raise ValueError("Invalid cached JPEG checksum")
            else:
                response = local.session.get(
                    f"https://open-images-dataset.s3.amazonaws.com/{split}/{image}.jpg",
                    timeout=(8, 30),
                )
                response.raise_for_status()
                raw = response.content
                tag = response.headers.get("ETag", "").strip('"')
                if (
                    len(tag) == 32
                    and hashlib.md5(raw, usedforsecurity=False).hexdigest() != tag
                ):
                    raise ValueError("S3 checksum mismatch")
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                box = tuple(round(a * b) for a, b in zip(row["box"], (w, h, w, h)))
                cropped = im.crop(box).convert("RGB")
                result = np.asarray(
                    cropped.resize((128, 128), Image.Resampling.BILINEAR)
                ).transpose(2, 0, 1)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
                tmp.replace(path)
            return result
        except (requests.RequestException, OSError, ValueError) as error:
            if path.is_file():
                path.rename(path.with_suffix(".invalid"))
            if attempt == 4:
                raise RuntimeError(f"Failed {split}/{image}") from error
            time.sleep(2**attempt)


def pack(root, split, pilot, workers):
    rows = json.loads((root / (split + ".json")).read_text())["rows"]
    if pilot:
        rows = rows[: PILOT[split]]
    out = root / ("pilot" if pilot else "full")
    out.mkdir(exist_ok=True)
    (root / "cache" / split).mkdir(parents=True, exist_ok=True)
    arrays = {}
    for size in [128, 64] if pilot else [128]:
        arrays[size] = np.lib.format.open_memmap(
            out / f"{split}_{size}.tmp",
            mode="w+",
            dtype=np.uint8,
            shape=(len(rows), 3, size, size),
        )
    start = time.monotonic()

    def results(pool):
        # Bound queued images even when an early request needs a retry.
        window = workers * 8
        for offset in range(0, len(rows), window):
            yield from pool.map(
                lambda row: crop(root, row), rows[offset : offset + window]
            )

    with ThreadPoolExecutor(workers) as pool:
        for i, arr in enumerate(results(pool)):
            arrays[128][i] = arr
            if pilot:
                small = Image.fromarray(arr.transpose(1, 2, 0)).resize(
                    (64, 64), Image.Resampling.BILINEAR
                )
                arrays[64][i] = np.asarray(small).transpose(2, 0, 1)
            if (i + 1) % 100 == 0:
                print(
                    f"{split} {i + 1}/{len(rows)} {(i + 1) / (time.monotonic() - start):.1f} crops/s",
                    flush=True,
                )
    for size, a in arrays.items():
        a.flush()
        (out / f"{split}_{size}.tmp").replace(out / f"{split}_{size}.npy")
    labels_path = out / f"{split}_labels.npy"
    temp = labels_path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream, np.array([r["label"] for r in rows], np.int32))
    temp.replace(labels_path)


def verify_manifests(root):
    seen = set()
    for split, total in TOTAL.items():
        path = root / f"{split}.json"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != EXPECTED[split]:
            raise ValueError(f"{path} differs from pinned OI-20 selection")
        manifest = json.loads(data)
        ids = {row["image"] for row in manifest["rows"]}
        if len(ids) != total or seen.intersection(ids):
            raise ValueError(f"Incorrect number of unique source images for {split}")
        seen.update(ids)
    print(f"Verified {len(seen)} unique source IDs in disjoint splits")


def verify_packed(root, pilot):
    for split in PILOT if pilot else TOTAL:
        for size in [64, 128] if pilot else [128]:
            ds = Dataset(root, split, size, pilot)
            # Exercise arbitrary ordering and the partial final batch.
            indices = np.random.default_rng(42).permutation(len(ds))
            for offset in range(0, len(ds), 128):
                ids = indices[offset : offset + 128]
                x, y = ds.batch(ids)
                if (
                    x.dtype != np.float32
                    or not x.flags.c_contiguous
                    or not np.array_equal(np.rint(x * 255), ds.images[ids])
                    or not np.array_equal(y, ds.labels[ids])
                ):
                    raise ValueError(f"Incorrect loader output for {split} at {offset}")
            print(f"{split} {size}px {len(ds)} verified {ds.manifest_sha256}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["manifest", "pilot", "full", "verify-pilot", "verify-full"]
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("Use 1 through 32 workers")
    root = args.root.expanduser()
    if args.action == "manifest":
        for split in TOTAL:
            make_manifest(root, split)
    verify_manifests(root)
    if args.action == "manifest":
        return
    pilot = args.action.endswith("pilot")
    if args.action in ("pilot", "full"):
        for split in PILOT if pilot else TOTAL:
            pack(root, split, pilot, args.workers)
    verify_packed(root, pilot)


if __name__ == "__main__":
    main()
