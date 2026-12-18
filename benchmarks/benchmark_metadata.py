"""Identify the actual training packages and host, independent of the checkout."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from tuning.cases import SUITE_VERSION

# Checkout paths mapped to wheel paths. Preserve the existing package-relative
# keys for older releases and add only the files actually present.
EXTRA_SOURCES = {
    "python/ember_build.py": "ember_build.py",
    "python/ember_backend.py": "ember_backend.py",
    "scripts/map_generic.mojo.in": "ember/map_generic.mojo.in",
}


def source_hash(files):
    digest = hashlib.sha256()
    for path, data in sorted(files.items(), key=lambda item: Path(item[0]).parts):
        digest.update(path.encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def fingerprint(folder):
    files = {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.suffix in {".mojo", ".py"} and "__mojocache__" not in p.parts
    }
    for name in EXTRA_SOURCES.values():
        path = folder.parent / name
        if path.is_file():
            files[name] = path.read_bytes()
    return source_hash(files)


def compiler_metadata(ember):
    """Report the compiler in use even when the stock distribution is installed."""
    selection = getattr(ember, "_selection", None)
    if selection is not None:
        selection.check_driver()
        return {
            "mojo": selection.version,
            "map_backend": "generic" if selection.generic else "generated",
        }
    driver = os.environ.get("MODULAR_MOJO_MAX_DRIVER_PATH")
    if driver:
        env = os.environ.copy()
        env.pop("MODULAR_MOJO_MAX_DRIVER_PATH")
        info = subprocess.check_output(
            [driver, "--version"], env=env, text=True, timeout=15
        ).split()
        if len(info) < 2 or info[0] != "Mojo":
            raise ValueError("Unrecognized active Mojo driver")
        return {"mojo": info[1]}
    return {"mojo": version("mojo")}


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
        "suite_version": SUITE_VERSION,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ember": ember.__version__,
        "ember_source_sha256": fingerprint(Path(ember.__file__).parent),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        **compiler_metadata(ember),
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
    record = metadata()
    if len(sys.argv) > 1:
        from gpu_submission import collect

        collect(Path(sys.argv[1]), record)
    json.dump(record, sys.stdout, indent=2)
    print()
