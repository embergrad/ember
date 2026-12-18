"""Collect and independently check GPU build evidence without importing Ember."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from benchmark_metadata import EXTRA_SOURCES, source_hash
from tuning import profiles

ROOT = Path(__file__).resolve().parents[1]
RELEASES = json.loads(Path(__file__).with_name("gpu_releases.json").read_text())
PROFILE_DIRS = ("experiments/tuning/profiles", "benchmarks/tuning/profiles")
SOURCES = ("ember", "python/ember", *EXTRA_SOURCES, *PROFILE_DIRS, "pyproject.toml")
DATASET_HASH = "fb484540d82a36b032acc54df5095d1dfa03f50b9be965346d22b4f075ad5f13"


def accepted_runner(release, digest):
    """Only allow explicitly reviewed runner revisions for this release."""
    return digest in (release["runner"], *release.get("compatible_runners", []))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def archive_sources(archive, *, checkout):
    """Use the installed fingerprint keys for both Git archives and wheels."""
    files = {}
    # The template predates the selector. Earlier wheels did not include it.
    packaged = "python/ember_backend.py" in archive.namelist()
    for name in archive.namelist():
        if checkout and packaged and name in EXTRA_SOURCES:
            files[EXTRA_SOURCES[name]] = archive.read(name)
        elif not checkout and name in EXTRA_SOURCES.values():
            files[name] = archive.read(name)
        else:
            path = name.removeprefix("python/") if checkout else name
            if path.startswith("ember/") and path.endswith((".mojo", ".py")):
                files[path.removeprefix("ember/")] = archive.read(name)
    return files


def release_match(meta):
    release = RELEASES.get(meta["ember"])
    return bool(
        release
        and meta["ember_wheel_sha256"] == release["wheel"]
        and meta["ember_source_sha256"] == release["source"]
        and accepted_runner(release, meta["runner_sha256"])
    )


def identity(meta):
    """Reconstruct the committed package and selector from local Git objects."""
    commit = meta["checkout"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a full checkout commit")
    base = RELEASES.get(meta["base_version"])
    if not base:
        raise ValueError("Unknown base release. Check gpu_releases.json")
    pr = meta.get("pull_request")
    if pr is not None and (type(pr) is not int or pr <= 0):
        raise ValueError("Expected a positive pull request number")
    if not re.fullmatch("[0-9a-f]{64}", meta["ember_wheel_sha256"]):
        raise ValueError("Invalid wheel digest")
    official = (
        release_match(meta) and meta["base_version"] == meta["ember"] and pr is None
    )
    revision = base["commit"] if official else commit
    git("merge-base", "--is-ancestor", base["commit"], commit)
    # Older reports reference commits before the benchmark directory move.
    runner = "benchmarks/train_gpu.py"
    if not git("ls-tree", "--name-only", commit, "--", runner).strip():
        runner = "experiments/train_gpu.py"
    digest = hashlib.sha256(git("show", f"{commit}:{runner}")).hexdigest()
    if meta["runner_sha256"] != digest or not accepted_runner(base, digest):
        raise ValueError("Training protocol differs from the reference runner")
    sources = (
        git("ls-tree", "--name-only", revision, "--", *SOURCES).decode().splitlines()
    )
    paths = SOURCES
    if "python/ember_backend.py" not in sources:
        paths = tuple(name for name in SOURCES if name not in EXTRA_SOURCES)
        sources = [name for name in sources if name in paths]
    patch = git(
        "diff",
        "--no-color",
        "--diff-algorithm=myers",
        "--binary",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--full-index",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        base["commit"],
        revision,
        "--",
        *paths,
    )
    with ZipFile(
        io.BytesIO(git("archive", "--format=zip", revision, *sources))
    ) as archive:
        files = archive_sources(archive, checkout=True)
        items = [
            json.loads(archive.read(name))
            for name in archive.namelist()
            if name.startswith(PROFILE_DIRS) and name.endswith(".json")
        ]
    if source_hash(files) != meta["ember_source_sha256"]:
        raise ValueError("Installed Ember differs from the claimed source commit")
    cards = [profiles.validate(item) for item in items]
    legacy = all(
        profiles.OPTIONAL_SETTINGS.isdisjoint(item["settings"]) for item in items
    ) and (b"var rgb3_forward:" not in files["kernels/gpu/_profiles.mojo"])
    selector = profiles.generate(cards, legacy=legacy)
    if "experiments/tuning/profiles" in sources:
        selector = selector.replace(
            "benchmarks/tuning/profiles.py", "experiments/tuning/profiles.py"
        )
    if selector.strip() != files["kernels/gpu/_profiles.mojo"].decode().strip():
        raise ValueError("Regenerate the GPU profile selector")
    device = {
        "name": meta["gpu"],
        "sm": int(meta["sm"].replace(".", "")),
        "sms": meta["sms"],
    }
    settings = profiles.resolve(cards, device)
    return {
        "kind": "official" if official else ("community" if pr else "development"),
        "source_commit": revision,
        "base_commit": base["commit"],
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "profile": "general" if settings is profiles.DEFAULTS else "matched",
        "settings": (
            {k: v for k, v in settings.items() if k not in profiles.OPTIONAL_SETTINGS}
            if legacy
            else settings
        ),
    }, patch


def gpu_test_source(meta):
    """Keep the correctness check compatible with published pre-0.4 wheels."""
    path = "test/python/test_gpu.py"
    if release_match(meta) and meta["ember"] in {"0.3.8", "0.3.9"}:
        commit = RELEASES[meta["ember"]]["commit"]
        return git("show", f"{commit}:{path}")
    return (ROOT / path).read_bytes()


def collect(folder, meta):
    wheel = Path(os.environ["EMBER_BENCH_WHEEL"])
    with ZipFile(wheel) as archive:
        files = archive_sources(archive, checkout=False)
    if source_hash(files) != meta["ember_source_sha256"]:
        raise ValueError("Wheel does not match installed Ember sources")
    meta.update(
        schema=2,
        base_version=os.getenv("EMBER_BENCH_BASE", meta["ember"]),
        pull_request=int(os.environ["EMBER_BENCH_PR"])
        if os.getenv("EMBER_BENCH_PR")
        else None,
        ember_wheel_sha256=digest(wheel),
    )
    meta["build"], patch = identity(meta)
    (folder / "source.patch").write_bytes(patch)
    (folder / "test_gpu.py").write_bytes(gpu_test_source(meta))
    meta["datasets_sha256"] = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for dataset in ("mnist", "sd19")
        for p in sorted((ROOT / "data" / dataset).glob("*.npy"))
        if p.name
        in {
            "train_images.npy",
            "train_labels.npy",
            "test_images.npy",
            "test_labels.npy",
        }
        or (dataset == "sd19" and p.name == "stats.npy")
    }


def test_evidence(folder):
    path = folder / "gpu-tests.xml"
    cases = ET.parse(path).findall(".//testcase")
    if (
        len({c.get("name") for c in cases}) < 29
        or any(len(c) for c in cases)
        or not any(c.get("name") == "test_replay_long_k_mlp" for c in cases)
    ):
        raise ValueError(
            "Require passing GPU tests including long-K replay, with no skips"
        )
    return {"passed": len(cases), "sha256": digest(path)}


def check_destination(root, kind, incomplete, reviewed=False):
    docs = ROOT / "docs"
    if not root.resolve().is_relative_to(docs):
        return
    expected = (
        docs / "performance" / ("results" if kind == "official" else "development")
    )
    if (
        incomplete
        or (kind == "community" and not reviewed)
        or root.resolve() != expected
    ):
        raise ValueError(
            "Stage incomplete or community runs outside docs. Use results for releases and development for reviewed builds"
        )


def check_site():
    """Prevent accidentally linking a candidate in the official results table."""
    perf = ROOT / "docs/performance"
    table = (
        (perf / "results.md")
        .read_text()
        .split("## GPU training", 1)[1]
        .split("###", 1)[0]
    )
    for link in re.findall(r"\]\(([^)]+)\)", table):
        if not re.fullmatch(r"results/[a-z0-9.-]+/index.md", link) or ".." in link:
            raise ValueError(f"Unexpected official report link {link}")
        if not (perf / link).with_name("metadata.json").is_file():
            raise ValueError(f"Missing release metadata for {link}")
    for root in (perf / "results", perf / "development"):
        for path in root.glob("*/metadata.json"):
            meta = json.loads(path.read_text())
            if (path.parent / "failures.json").exists():
                raise ValueError("Incomplete report in site")
            if meta.get("schema") == 1:
                # The original 0.3.8 measurement predates test receipts.
                if (
                    path.parent.name
                    != "2026-12-13-nvidia-geforce-rtx-5060-ti-ember-0.3.8-pytorch-2.15.0-cu132"
                    or not release_match(meta)
                ):
                    raise ValueError("Unverified legacy report")
                kind = "official"
            else:
                expected, _ = identity(meta)
                if (
                    meta.get("schema") != 2
                    or meta["build"] != expected
                    or meta["gpu_tests"]["passed"] < 29
                ):
                    raise ValueError(f"Invalid report provenance in {path}")
                kind = expected["kind"]
            check_destination(root, kind, False, reviewed=True)


def measurements(folder):
    return {
        path.name: digest(path)
        for pattern in (
            "*.jsonl",
            "*.stderr",
            "*.memory.csv",
            "metadata.json",
            "failed.txt",
        )
        for path in sorted(folder.glob(pattern))
    }


def validate(folder, meta, *, allow_failures=False, preflight=False):
    if meta.get("schema") != 2:
        raise ValueError("Run with EMBER_BENCH_WHEEL for submission evidence")
    for key in (
        "gpu",
        "driver",
        "sm",
        "platform",
        "python",
        "cuda",
        "torch",
        "numpy",
        "mojo",
        "ember",
    ):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(f"Missing environment field {key}")
    if (
        not re.fullmatch(r"[0-9]+\.[0-9]", meta["sm"])
        or type(meta.get("sms")) is not int
        or meta["sms"] <= 0
    ):
        raise ValueError("Invalid GPU compute capability or SM count")
    expected, patch = identity(meta)
    if meta["build"] != expected or (folder / "source.patch").read_bytes() != patch:
        raise ValueError("Build classification, profile or patch differs from Git")
    if meta["gpu_tests"] != test_evidence(folder):
        raise ValueError("GPU test evidence changed")
    if (folder / "failed.txt").exists() and not allow_failures:
        raise ValueError("Resolve failed processes before submitting a full run")
    if (
        hashlib.sha256(
            json.dumps(meta["datasets_sha256"], sort_keys=True).encode()
        ).hexdigest()
        != DATASET_HASH
    ):
        raise ValueError("Dataset hashes differ from the reference suite")
    if not preflight and measurements(folder) != json.loads(
        (folder / "measurements.json").read_text()
    ):
        raise ValueError("Measurement files changed after the run")
    return expected["kind"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-site"]:
        check_site()
        sys.exit(0)
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["--finish"]:
        with (folder / "measurements.json").open("x") as f:
            json.dump(measurements(folder), f, indent=2)
        sys.exit(0)
    path = folder / "metadata.json"
    meta = json.loads(path.read_text())
    meta["gpu_tests"] = test_evidence(folder)
    print(validate(folder, meta, preflight=True), meta["build"])
    path.write_text(json.dumps(meta, indent=2) + "\n")
