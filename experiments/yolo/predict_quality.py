"""Run a quality-grid checkpoint on local images, in original pixel coordinates."""

import argparse
import json
from pathlib import Path
import numpy as np

from predict import predict
from quality_data import SIZES, layout
from quality_evaluate import decode
from quality_model import Inference, build_model
from train import digest


def detector(path, device):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(archive["metadata"].item())
        state = {k: archive[k] for k in archive.files if k != "metadata"}
    cfg = info["config"]
    classes = cfg["classes"]
    if (
        cfg["model"] != "quality-grid"
        or cfg["stage"] not in ("base", "bn", "bce", "iou")
        or cfg["size"] not in SIZES
        or type(cfg["multiscale"]) is not bool
        or type(cfg.get("deeper", False)) is not bool
        or type(cfg.get("pyramid", False)) is not bool
        or (cfg.get("pyramid") and (not cfg["multiscale"] or cfg["stage"] == "base"))
        or not isinstance(classes, list)
        or len(classes) != 20
        or not all(isinstance(s, str) and s.strip() for s in classes)
        or len(set(classes)) != 20
        or info["epoch"] < 1
        or info["sha256"] != digest(state)
    ):
        raise ValueError("Invalid quality-grid checkpoint")
    model = build_model(
        20,
        seed=cfg["seed"],
        device=device,
        bn=cfg["stage"] != "base",
        multiscale=cfg["multiscale"],
        deeper=cfg.get("deeper", False),
        pyramid=cfg.get("pyramid", False),
    )
    model.load_state_dict(state)
    inference = Inference(model, 1, cfg["size"], 20, graph=False)

    def infer(x):
        scores = inference(x)
        if scores.shape != (1, *layout(cfg["size"], cfg["multiscale"])):
            raise ValueError("Unexpected output shape")
        return scores

    return infer, classes, cfg["size"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--score", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0 <= args.score <= 1:
        parser.error("--score must be between zero and one")
    infer, classes, size = detector(args.checkpoint, args.device)
    for path in args.images:
        row = predict(infer, classes, path, args.score, size=size, decoder=decode)
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
