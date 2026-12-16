"""Run an OI-20 detector checkpoint on local images and print JSON Lines."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data import SIZE
from ember_model import Inference, build_model
from evaluate import decode
from train import load


def detector(path, device):
    with np.load(path, allow_pickle=False) as archive:
        classes = json.loads(archive["metadata"].item())["classes"]
    if (
        not isinstance(classes, list)
        or len(classes) != 20
        or not all(isinstance(s, str) and s.strip() for s in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Expected 20 distinct OI-20 class names")
    info, state = load(path, classes)
    if info.get("model") != "yolo-grid8" or info["epochs"] < 1:
        raise ValueError("Expected a trained yolo-grid8 checkpoint")
    model = build_model(len(classes), device=device)
    model.load_state_dict(state)
    return Inference(model, 1, SIZE, len(classes), graph=False), classes


def predict(infer, classes, image, score_threshold, *, size=SIZE, decoder=decode):
    # Match the training PNG/JPEG raster, without EXIF rotation or letterboxing.
    with Image.open(image) as im:
        width, height = im.size
        rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        x = np.ascontiguousarray(np.asarray(rgb).transpose(2, 0, 1), dtype=np.float32)
    x *= np.float32(1 / 255)
    rows = decoder(infer(x[None]), score_threshold=score_threshold)[0]
    return {
        "image": str(image),
        "width": width,
        "height": height,
        "detections": [
            {
                "class": classes[int(label)],
                "score": float(score),
                "xyxy": (box * np.array([width, height, width, height])).tolist(),
            }
            for label, score, *box in rows
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--score", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0 <= args.score <= 1:
        parser.error("--score must be between zero and one")
    infer, classes = detector(args.checkpoint, args.device)
    for path in args.images:
        row = predict(infer, classes, path, args.score)
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
