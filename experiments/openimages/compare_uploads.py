"""Validate matched OI-20 upload pairs without timing staging separately."""

import argparse
import json
from pathlib import Path

from compare import MATCH, read, require, summarize
from seed_parity import checkpoint, quality
from torch_train import read_initial

MODES = ("ember", "cuda-graph", "reduce-overhead-cl")


def load_pair(root, suffix, mode, initial):
    results = {}
    evidence = []
    for protocol in ("sync", "pipeline"):
        train, test = (
            root / f"oi20-upload-{mode}-{protocol}-{split}-{suffix}"
            for split in ("train", "test")
        )
        cfg, test_sha, gpu, info = summarize(
            train, test, pipeline=protocol == "pipeline"
        )
        rows = read(train / "metrics.jsonl")
        evaluation = read(test / "metrics.jsonl")
        start = rows[0]
        require(
            info["train_id"] == train.name and info["test_id"] == test.name,
            "Directory/run ID mismatch",
        )
        require(gpu and info["gpu_samples"], "Missing training GPU telemetry")
        require(cfg["seed"] == 42 and cfg["lr"] == 0.01, "Unexpected optimizer or seed")
        require(
            cfg["mode"] == ("graph" if mode == "ember" else mode),
            "Wrong execution mode",
        )
        fields = ["trainer_sha256"]
        if mode == "ember":
            fields += ["extension_sha256", "mojo"]
            require(cfg["ember"] == initial["ember"], "Ember version mismatch")
        else:
            fields += ["cuda", "cudnn", "device"]
            require(
                cfg["framework"] == "pytorch"
                and cfg["initial_sha256"] == initial["sha256"]
                and cfg["source_ember"] == initial["ember"],
                "Wrong PyTorch initialization",
            )
        for field in fields:
            require(
                start[field] == evaluation[0][field],
                f"Test differs from training: {field}",
            )
        events = [r for r in rows if r["kind"] == "metric"] + [evaluation[1]]
        scores = [quality(r, cfg["classes"]) for r in events]
        data = checkpoint(train / "last.npz", cfg)
        evidence.append((cfg, test_sha, gpu, start, scores, data))
        results[protocol] = {
            k: v for k, v in info.items() if v is not None and not k.endswith("load_s")
        }
        results[protocol].update({k: start[k] for k in fields})
        if "slot_steps" in rows[-1]:
            results[protocol].update(
                slot_steps=rows[-1]["slot_steps"], tail_steps=rows[-1]["tail_steps"]
            )
    a, b = evidence
    require(a[:3] == b[:3], f"{mode} configuration, test split or GPU mismatch")
    for field in fields:
        if field != "extension_sha256":
            require(a[3][field] == b[3][field], f"{mode} mismatched {field}")
    if mode == "ember":
        require(
            a[3]["extension_sha256"] != b[3]["extension_sha256"],
            "Expected separate Ember builds",
        )
    require(a[4] == b[4], f"{mode} per-epoch quality differs between protocols")
    require(a[5] == b[5], f"{mode} checkpoint arrays differ between protocols")
    sync, pipe = results["sync"], results["pipeline"]
    results["wall_ratio"] = sync["wall_s"] / pipe["wall_s"]
    results["warm_ratio"] = sync["warm_total_s"] / pipe["warm_total_s"]
    shared = ({k: a[0][k] for k in MATCH}, a[1], a[2])
    build = (
        (a[0]["torch"], a[3]["cuda"], a[3]["cudnn"], a[3]["trainer_sha256"])
        if mode != "ember"
        else None
    )
    return shared, build, results


def compare_uploads(root, suffix, init, pipeline_init):
    initial, _ = read_initial(init)
    other, _ = read_initial(pipeline_init)
    require(initial == other, "Ember builds exported different initial weights")
    refs = []
    output = {}
    for mode in MODES:
        common, torch, results = load_pair(root, suffix, mode, initial)
        refs.append((common, torch))
        output[mode] = results
    require(
        all(ref[0] == refs[0][0] for ref in refs),
        "Mismatched experiment, manifests or device",
    )
    require(refs[1][1] == refs[2][1], "Torch builds or trainers differ")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("suffix")
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--pipeline-init", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            compare_uploads(args.root, args.suffix, args.init, args.pipeline_init),
            indent=2,
            allow_nan=False,
        )
    )
