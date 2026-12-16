"""Validate three complete OI-20 Ember builds using total elapsed time.

Accept the upload experiment only in the last slot. Its staging overlaps
computation, so the runner deliberately omits load-time comparisons.
"""

import argparse
import json
from pathlib import Path

from compare import check_ember_upload, read, require, summarize


def compare_builds(stock, default, pipeline):
    result = {}
    reference = None
    for name, pair in (("stock", stock), ("default", default), ("pipeline", pipeline)):
        config, test_hash, gpu, summary = summarize(*pair, pipeline=name == "pipeline")
        start, heldout = (read(p / "metrics.jsonl")[0] for p in pair)
        require(config["mode"] == "graph" and "ember" in config, "Expected Ember graph")
        require(gpu and summary["gpu_samples"], "Missing telemetry")
        for field in ("extension_sha256", "trainer_sha256", "mojo"):
            require(
                start[field] and start[field] == heldout[field],
                f"{field} differs at test",
            )
        evidence = (config, test_hash, gpu, start["trainer_sha256"], start["mojo"])
        if reference is None:
            reference = evidence
        require(reference == evidence, "Unmatched builds, dataset, trainer or hardware")
        binary = start["extension_sha256"]
        if name != "stock":
            require(
                binary != result["stock"]["extension_sha256"],
                "Expected separate extension binaries",
            )
        if name == "pipeline":
            check_ember_upload(result["default"]["extension_sha256"], start)
        result[name] = dict(
            extension_sha256=binary,
            **{
                k: v
                for k, v in summary.items()
                if v is not None and not k.endswith("load_s")
            },
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "default", "pipeline"):
        parser.add_argument(
            "--" + name, nargs=2, type=Path, metavar=("TRAIN", "TEST"), required=True
        )
    args = parser.parse_args()
    print(json.dumps(compare_builds(**vars(args)), indent=2, allow_nan=False))
