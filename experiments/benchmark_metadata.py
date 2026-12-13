"""Identify the actual training packages and host, independent of the checkout."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def fingerprint(folder):
    digest = hashlib.sha256()
    sources = sorted(
        p
        for p in folder.rglob("*")
        if p.suffix in {".mojo", ".py"} and "__mojocache__" not in p.parts
    )
    for path in sources:
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def metadata():
    import torch

    import ember

    if not ember.gpu_count() or not torch.cuda.is_available():
        raise RuntimeError("Both frameworks need GPU access")
    if torch.__version__.split(".")[:2] != ["2", "15"]:
        raise RuntimeError(
            "Training benchmarks require PyTorch 2.15.x. Use Python 3.12 and uv sync --locked."
        )
    gpu = torch.cuda.get_device_properties(0)
    return {
        "schema": 1,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ember": ember.__version__,
        "ember_source_sha256": fingerprint(Path(ember.__file__).parent),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "mojo": version("mojo"),
        "numpy": version("numpy"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu.name,
        "sm": f"{gpu.major}.{gpu.minor}",
        "sms": gpu.multi_processor_count,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()[0],
        "runner_sha256": hashlib.sha256(
            Path(__file__).with_name("train_gpu.py").read_bytes()
        ).hexdigest(),
        "checkout": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    }


if __name__ == "__main__":
    json.dump(metadata(), sys.stdout, indent=2)
    print()
